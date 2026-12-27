// SPDX-License-Identifier: AGPL-3.0-or-later

use serde::Deserialize;

/// Check retained JSON integers before decoding a bounded choice request.
/// A float supplied by the caller is already a binary64 observation:
/// lost precision before this boundary cannot be detected or recovered.
pub fn check_choice_integers(value: &serde_json::Value) -> Result<(), &'static str> {
    fn check(v: &serde_json::Value, depth: u32) -> Result<(), &'static str> {
        use serde_json::Value;
        if depth > super::ORBIT_MAX_DEPTH {
            return Err("choice orbit exceeds JSON depth limit");
        }
        match v {
            Value::Number(n) => {
                // Widen the return conversion: saturating at MAX would
                // otherwise hide a round-up to 2^63 or 2^64.
                if n.as_i64()
                    .is_some_and(|x| (x as f64) as i128 != i128::from(x))
                    || n.as_u64()
                        .is_some_and(|x| (x as f64) as u128 != u128::from(x))
                {
                    return Err("choice orbit integer cannot be represented exactly as binary64; center the input before conversion");
                }
            }
            Value::Array(a) => {
                for item in a {
                    check(item, depth + 1)?;
                }
            }
            Value::Object(o) => {
                for item in o.values() {
                    check(item, depth + 1)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
    check(value, 0)
}

// Struct derives also accept positional arrays. Require field names
// without collecting into a map that would erase duplicate keys.
pub(in crate::inference) fn named_fields<'de, T: Deserialize<'de>, D: serde::Deserializer<'de>>(
    d: D,
    expected: &'static str,
) -> Result<T, D::Error> {
    struct Named<T>(&'static str, std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for Named<T> {
        type Value = T;
        fn expecting(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            out.write_str(self.0)
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(serde::de::value::MapAccessDeserializer::new(map))
        }
    }
    d.deserialize_map(Named(expected, std::marker::PhantomData))
}

// Declare the Rust fields only once. The private struct handles field
// names, duplicate and unknown keys, and defaults without accepting an
// array ordered according to the current source declaration.
macro_rules! named_request {
    (
        $(#[$meta:meta])*
        pub struct $name:ident {
            $(
                $(#[doc = $doc:expr])*
                $(#[serde($($serde:tt)*)])?
                pub $field:ident: $ty:ty,
            )+
        }
    ) => {
        $(#[$meta])*
        pub struct $name {
            $($(#[doc = $doc])* pub $field: $ty,)+
        }
        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(d:D) -> Result<Self,D::Error> {
                #[derive(serde::Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Fields {
                    $($(#[serde($($serde)*)])? $field: $ty,)+
                }
                let Fields { $($field,)+ } = $crate::inference::choice_orbit::wire::named_fields(
                    d,concat!("a named ", stringify!($name), " object")
                )?;
                Ok(Self { $($field,)+ })
            }
        }
    };
}
pub(in crate::inference) use named_request;

#[cfg(test)]
mod tests {
    use super::super::*;

    #[test]
    fn exact_integer_checks_cover_both_edges_of_the_wire_domain() {
        for n in [
            serde_json::json!(i64::MAX),
            serde_json::json!(u64::MAX),
            serde_json::json!(-9007199254740993i64),
        ] {
            assert!(check_choice_integers(&serde_json::json!({"logits":[[0,n]]})).is_err());
        }
        check_choice_integers(&serde_json::json!([i64::MIN, 9007199254740994u64, 1e38])).unwrap();
    }

    #[test]
    fn existing_orbit_json_also_requires_names() {
        assert!(
            serde_json::from_str::<ChoiceOrbitRequest>(r#"[[[1,0],[0,1]],null,"weights"]"#)
                .is_err()
        );
        assert!(
            serde_json::from_str::<ChoiceOrbitPenaltyRequest>(r#"[[[1,0],[0,1]],null,0,1,1]"#)
                .is_err()
        );
    }

    #[test]
    fn named_requests_keep_omission_distinct_from_positional_guessing() {
        macro_rules! rejects {
            ($ty:ty,$positional:literal) => {
                assert!(serde_json::from_str::<$ty>($positional).is_err());
            };
        }
        rejects!(
            ChoiceEventRequest,
            "[[1,1],[1,1],[[true,false],[false,true]]]"
        );
        rejects!(
            ChoiceLimitedEventRequest,
            "[[1,1],[1,1],[[true,false],[false,true]],[]]"
        );
        rejects!(ChoicePathRequest, "[[[[1,0]]]]");
        rejects!(ChoiceTraceSpec, "[2,[0],1,null]");
        rejects!(ChoiceTraceEdit, "[[0,1],null,null]");
        rejects!(ChoiceTraceQuery, "[[0],false]");
        rejects!(ChoiceTransportRequest, "[[[1,2],[2,1]],[[1,0]],1,1]");
        rejects!(ChoiceTransportSpec, "[[[1,0]],1,1]");
        rejects!(ChoiceProbeRequest, "[[[0,1]],1,\"root\",1]");
        rejects!(ChoiceTargetRequest, "[[[0,1]],[[1,0]],1,\"root\",1]");
        rejects!(ChoiceWeaveSpec, "[[1,1],[1,1],null]");
        rejects!(ChoiceDecisionRequest, "[[[0,1]],[0,1],[0],[1],null,null]");
        rejects!(ChoiceTraceQuery, r#"{"ids":[0],"ids":[1]}"#);
        rejects!(ChoiceTraceQuery, r#"{"ids":[0],"guess":true}"#);
        let query: ChoiceTraceQuery = serde_json::from_str(r#"{"ids":[0]}"#).unwrap();
        assert_eq!(query.ids, [0]);
        assert!(!query.include_hits);
        let probe: ChoiceProbeRequest =
            serde_json::from_str(r#"{"likelihoods":[[0,1]],"budget":1}"#).unwrap();
        assert_eq!(probe.geometry, ChoiceProbeGeometry::default());
        assert!(probe.ridge > 0.);
    }
}
