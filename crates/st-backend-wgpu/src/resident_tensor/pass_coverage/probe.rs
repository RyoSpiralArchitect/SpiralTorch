//! Retain one producer's unreduced guard for the same stamped snapshot.
//! The public operation still owns the dispatch, reduction and submission.
use std::cell::Cell;

// Neither the clear nor the rejected state written by guard capture.
// The high invalid bit remains set if the publication pass never ran.
pub(in crate::resident_tensor) const UNPUBLISHED: u32 = super::INVALID_TENSOR_FLAG | 2;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static FLAGS: Cell<Option<wgpu::Buffer>> = const { Cell::new(None) };
}

pub(super) fn active() -> bool {
    ACTIVE.get()
}

pub(super) fn retain(flags: wgpu::Buffer) {
    assert!(
        FLAGS.replace(Some(flags)).is_none(),
        "multiple coverage buffers"
    );
}

pub(in crate::resident_tensor) fn one<T>(run: impl FnOnce() -> T) -> (T, wgpu::Buffer) {
    FLAGS.with(|slot| with_slot(slot, run))
}

// The slot can hold a sentinel instead of a GPU handle in the unwind test.
fn with_slot<B, T>(slot: &Cell<Option<B>>, run: impl FnOnce() -> T) -> (T, B) {
    struct Reset<'a, B>(&'a Cell<Option<B>>);
    impl<B> Drop for Reset<'_, B> {
        fn drop(&mut self) {
            ACTIVE.set(false);
            self.0.take();
        }
    }
    assert!(!ACTIVE.replace(true), "nested coverage probe");
    let _reset = Reset(slot);
    let output = run();
    (output, slot.take().expect("missing coverage buffer"))
}

#[test]
fn ordinary_producers_start_invalid() {
    assert_eq!(super::initial_publication(), super::INVALID_TENSOR_FLAG);
}

pub(super) fn observe_for_test<T>(run: impl FnOnce() -> T) -> (T, ()) {
    let slot = Cell::new(None);
    with_slot(&slot, || {
        slot.set(Some(()));
        run()
    })
}

#[test]
fn coverage_probe_does_not_leak_across_threads_or_panics() {
    assert!(!active());
    let slot = Cell::new(None);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_slot(&slot, || {
            assert!(active());
            assert!(!std::thread::spawn(active).join().unwrap());
            slot.set(Some(17));
            panic!("interrupted operation");
        })
    }));
    let payload = panic.err().unwrap();
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"interrupted operation")
    );
    assert!(!active());
    assert_eq!(slot.get(), None);
    let result = with_slot(&slot, || {
        slot.set(Some(23));
        7
    });
    assert_eq!(result, (7, 23));
    assert!(!active());
    assert_eq!(slot.get(), None);
}
