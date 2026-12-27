# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed-width waves are not a license to truncate text."""
import pytest

import spiraltorch as st

pytestmark = pytest.mark.skipif(
    getattr(st, "_rs", None) is None,
    reason="Z-space text batches require the native extension",
)


def test_matching_the_existing_text_wave_never_adds_characters():
    words = ("cicada", "mantis", "tarantula", "moth", "\U0001f34e")
    batch = st.z.encode_many(words, width=18, temperature=.4)
    assert isinstance(batch, st.ZSpaceTextBatch)
    assert batch.widths == (12, 12, 18, 8, 2)
    assert batch.tensor.shape() == (5, 18)
    for word, width, row in zip(words, batch.widths, batch.tensor.tolist()):
        assert row == st.z[word, .4].tolist()[0] + [0.] * (18 - width)
    reverse = st.encode_zspace_batch(words[::-1], width=18, temperature=.4)
    assert reverse.tensor.tolist()[::-1] == batch.tensor.tolist()
    assert batch.report["coordinate_collisions"] == []
    assert batch.report["semantic_owner"] == "st-core::inference::zspace_text"


def test_an_overflow_is_visible_before_encoding():
    names = ["abc\u304b\u3099", "abc\u304b", "abc\u304c"]
    report = st.z.inspect_texts(names, width=8)
    assert report["overflow"] == [{"index": 0, "suffix": "\u3099"}]
    assert report["prefix_collisions"] == [[0, 1]]
    assert report["normalized_collisions"] == []
    assert report["coordinate_collisions"] is None
    with pytest.raises(ValueError, match="text 0 needs 10"):
        st.z.encode_many(names, width=8)
    fixed = st.z.encode_many(names, width=8, normalization="nfc")
    assert fixed.report["original_widths"] == [10, 8, 8]
    assert fixed.widths == (8, 8, 8)
    assert fixed.report["overflow"] == []
    assert fixed.report["normalized_collisions"] == [[0, 2]]
    assert fixed.report["coordinate_collisions"] == [[0, 2]]
    assert fixed.tensor.tolist()[0] == fixed.tensor.tolist()[2]


def test_wire_overhead_is_separate_from_the_input_budget():
    assert st.z.inspect_texts(["A" * 65537], width=2)["widths"] == [131074]
    assert st.z.inspect_texts(["\0" * 86] * 512, width=172)["overflow"] == []
    with pytest.raises(ValueError, match="budget"):
        st.z.inspect_texts(["a" * 262145], width=2)
    with pytest.raises((ValueError, UnicodeError)):
        st.z.inspect_texts(["\ud800"], width=2)


def test_unicode_and_wave_aliases_are_distinct():
    texts = ["room\u2460", "room1", "A", "\u3041"]
    raw = st.inspect_zspace_texts(texts, width=10)
    assert raw["normalized_collisions"] == []
    batch = st.encode_zspace_batch(texts, width=10, normalization="nfkc")
    assert batch.report["normalized_collisions"] == [[0, 1]]
    assert batch.report["coordinate_collisions"] == [[0, 1], [2, 3]]
    assert batch.widths == (10, 10, 2, 2)


def test_lifted_encoding_keeps_high_bits_and_reuses_low_alphabet():
    words = ["\u661f", "\u821f", "\u661f\u3092\u8fd4\u3059", "\u821f\u3092\u8fd4\u3059",
             "a\u0301", "\u00e1", "\U0010ffff", "ABC"]
    options = dict(width=8, normalization="nfc")
    old = st.z.encode_many(words, **options)
    assert old.report["encoding"] == "bucket"
    assert old.report["symbol_collisions"] == [[0, 1], [2, 3], [4, 5]]
    assert old.report["coordinate_collisions"] == old.report["symbol_collisions"]
    check = st.z.inspect_texts(words, encoding="lifted", **options)
    assert check["symbol_collisions"] == [[4, 5]]
    assert check["coordinate_collisions"] is None
    batch = st.z.encode_many(words, encoding="lifted", **options)
    assert batch.report == {**check, "coordinate_collisions": [[4, 5]]}
    rows = batch.tensor.tolist()
    assert rows[-1] == old.tensor.tolist()[-1]
    encoder = st.LanguageWaveEncoder(-1., .5)
    for word, width, row in zip(check["normalized"], batch.widths, rows):
        assert row[:width] == encoder.encode_lifted_z_space(word).tolist()[0]
        assert not any(row[width:])


def test_legacy_extension_cannot_claim_to_support_lifting(monkeypatch):
    monkeypatch.delattr(st._rs, "ZSPACE_TEXT_LIFTED_VERSION")
    assert st.check_example("zspace-text")["status"] == "available"
    assert st.check_example("zspace-lifted")["status"] == "missing"
    assert st.z.inspect_texts(["A"], width=2)["widths"] == [2]
    with pytest.raises(RuntimeError, match="matching native extension"):
        st.z.encode_many(["A"], width=2, encoding="lifted")


def test_nonfinite_spectra_must_not_look_like_valid_coordinates():
    encoder = st.LanguageWaveEncoder(-1., 2e38)
    with pytest.raises(ValueError, match="language_wave_spectrum"):
        st.z.encode_many(["\u661f\u661f", "\u821f\u821f"], width=4, encoding="lifted", temperature=2e38)
    with pytest.raises((ValueError, RuntimeError), match="language_wave_spectrum"):
        encoder.encode_lifted_wave("\u661f\u661f")


def test_objects_comparing_equal_to_bucket_are_not_strings():
    class Pretend:
        def __eq__(self, _):
            return True

    with pytest.raises(TypeError, match="encoding"):
        st.z.inspect_texts(["A"], width=2, encoding=Pretend())


@pytest.mark.parametrize("opts", [
    {"texts": []}, {"texts": [""]}, {"texts": "x"}, {"texts": [1]},
    {"texts": ["x"] * 513}, {"width": 3}, {"width": 0}, {"width": 2050},
    {"width": True}, {"curvature": 0}, {"temperature": 0}, {"temperature": float("inf")},
    {"normalization": "nfd"}, {"normalization": None}, {"normalization": {"nfkc": None}},
    {"encoding": None}, {"encoding": "lift"}, {"encoding": {"lifted": None}},
])
def test_bad_specs_do_not_guess(opts):
    for f in (st.z.encode_many, st.z.inspect_texts):
        with pytest.raises((ValueError, TypeError)):
            f(**{"texts": ["x"], "width": 2, **opts})
