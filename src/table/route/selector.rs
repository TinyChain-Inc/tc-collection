//! Parse Table selectors at the owning route boundary.

use std::{collections::HashMap, ops::Bound};

use b_table::{ColumnRange, Range};
use safecast::TryCastInto;
use tc_error::{TCResult, bad_request};
use tc_ir::{Id, Scalar};
use tc_value::Value;

#[derive(Debug)]
pub(super) enum KeyOrRange {
    All,
    Key(Vec<Value>),
    Range(Range<Id, Value>),
}

impl KeyOrRange {
    pub(super) fn parse(selector: Scalar) -> TCResult<Self> {
        match selector {
            Scalar::Value(Value::None) => Ok(Self::All),
            Scalar::Map(bounds) if !bounds.is_empty() => {
                let mut ranges = HashMap::with_capacity(bounds.len());

                for (column, bound) in bounds {
                    let equality = |value: Scalar| {
                        value
                            .try_cast_into(|value| {
                                bad_request!("invalid equality for {column}: {value:?}")
                            })
                            .map(ColumnRange::Eq)
                    };

                    let range = match bound {
                        Scalar::Map(mut bounds) if !bounds.is_empty() => {
                            if bounds.len() == 1
                                && let Some(value) = bounds.remove("eq")
                            {
                                let range = equality(value)?;
                                ranges.insert(column, range);
                                continue;
                            }

                            let (mut start, mut end) = (Bound::Unbounded, Bound::Unbounded);
                            for (name, value) in bounds {
                                let endpoint = match name.as_str() {
                                    "start" => &mut start,
                                    "end" => &mut end,
                                    _ => {
                                        return Err(bad_request!(
                                            "invalid bound {name} for {column}"
                                        ));
                                    }
                                };

                                let value: Value = value.try_cast_into(|value| {
                                    bad_request!("invalid {name} bound for {column}: {value:?}")
                                })?;
                                *endpoint = value.try_cast_into(|value| {
                                    bad_request!("invalid {name} bound for {column}: {value:?}")
                                })?;
                            }

                            ColumnRange::In((start, end))
                        }
                        value => equality(value)?,
                    };

                    ranges.insert(column, range);
                }

                Ok(Self::Range(ranges.into()))
            }
            selector => match selector
                .try_cast_into(|value| bad_request!("invalid Table selector: {value:?}"))?
            {
                Value::Tuple(key) if !key.is_empty() => Ok(Self::Key(key)),
                value => Err(bad_request!("invalid Table selector: {value:?}")),
            },
        }
    }
}
