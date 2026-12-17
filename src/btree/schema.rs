use std::{ops::Bound, sync::Arc};

use b_tree::Schema;
use destream::{de, en};
use safecast::{CastFrom, TryCastFrom};
use tc_error::{TCError, TCResult};
use tc_ir::Scalar;
use tc_value::{Value, ValueType};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BTreeColumnSchema {
    pub name: String,
    pub dtype: ValueType,
}

impl From<BTreeColumnSchema> for Value {
    fn from(column: BTreeColumnSchema) -> Self {
        Value::Tuple(vec![
            Value::from(column.name),
            Value::cast_from(column.dtype),
        ])
    }
}

impl BTreeColumnSchema {
    fn from_fields(name: Value, dtype: Value) -> TCResult<Self> {
        let Value::String(name) = name else {
            return Err(TCError::bad_request("expected a BTree column name"));
        };

        let dtype = ValueType::try_cast_from(dtype, |_| {
            TCError::bad_request("expected a BTree column dtype")
        })?;

        Ok(Self { name, dtype })
    }
}

impl TryFrom<Value> for BTreeColumnSchema {
    type Error = TCError;

    fn try_from(value: Value) -> TCResult<Self> {
        let Value::Tuple(fields) = value else {
            return Err(TCError::bad_request(
                "expected BTree schema column [name, dtype]",
            ));
        };

        let [name, dtype] = fields
            .try_into()
            .map_err(|_| TCError::bad_request("expected BTree schema column [name, dtype]"))?;

        Self::from_fields(name, dtype)
    }
}

impl<'en> en::IntoStream<'en> for BTreeColumnSchema {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        Value::from(self).into_stream(encoder)
    }
}

impl de::FromStream for BTreeColumnSchema {
    type Context = ();

    async fn from_stream<D: de::Decoder>(_: (), decoder: &mut D) -> Result<Self, D::Error> {
        // Tagged Value tuples belong to the Value codec, including its bounds.
        if decoder.peek_kind().await? == de::Kind::Map {
            return Self::try_from(Value::from_stream((), decoder).await?)
                .map_err(de::Error::custom);
        }

        struct Visitor;

        impl de::Visitor for Visitor {
            type Value = BTreeColumnSchema;

            fn expecting() -> &'static str {
                "BTree schema column [name, dtype]"
            }

            async fn visit_seq<A: de::SeqAccess>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let name = seq.expect_next::<Value>(()).await?;
                let dtype = seq.expect_next::<Value>(()).await?;
                if seq.next_element::<de::IgnoredAny>(()).await?.is_some() {
                    return Err(de::Error::custom("unexpected BTree schema column field"));
                }

                BTreeColumnSchema::from_fields(name, dtype).map_err(de::Error::custom)
            }
        }

        decoder.decode_seq(Visitor).await
    }
}

pub(crate) fn validate_columns(columns: &[BTreeColumnSchema]) -> TCResult<()> {
    if columns.is_empty() {
        return Err(TCError::bad_request("BTree schema must contain columns"));
    }

    Ok(())
}

pub(crate) fn normalize_row(columns: &[BTreeColumnSchema], row: &mut Value) -> TCResult<()> {
    let key = match (columns.len(), row) {
        (1, value) => std::slice::from_mut(value),
        (_, Value::Tuple(values)) => values,
        (arity, _) => {
            return Err(tc_error::bad_request!("BTree keys must have arity {arity}"));
        }
    };

    normalize_key(columns, key)
}

pub(super) fn key_fields(row: Value, width: usize, unwrap_singleton: bool) -> Vec<Value> {
    match row {
        Value::Tuple(fields) if width != 1 || unwrap_singleton => fields,
        value => vec![value],
    }
}

pub(super) fn normalize_key(columns: &[BTreeColumnSchema], key: &mut [Value]) -> TCResult<()> {
    if key.len() != columns.len() {
        return Err(tc_error::bad_request!(
            "BTree keys must have arity {}",
            columns.len()
        ));
    }

    for (i, (value, column)) in key.iter_mut().zip(columns).enumerate() {
        if !crate::decode::normalize_column(&column.dtype, value) {
            return Err(invalid_column(i, value, column));
        }
    }

    Ok(())
}

fn validate_key_columns(columns: &[BTreeColumnSchema], key: &[Value]) -> TCResult<()> {
    for (i, (value, column)) in key.iter().zip(columns).enumerate() {
        if !column.dtype.accepts(&value.class()) {
            return Err(invalid_column(i, value, column));
        }
    }

    Ok(())
}

fn invalid_column(i: usize, value: &Value, column: &BTreeColumnSchema) -> TCError {
    tc_error::bad_request!(
        "BTree key column {i} expected {:?} but got {:?}",
        column.dtype,
        value.class()
    )
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct StorageConfig {
    pub block_size: usize,
    pub order: usize,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            block_size: 4_096,
            order: 64,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BTreeSchema {
    storage: StorageConfig,
    columns: Arc<Vec<BTreeColumnSchema>>,
}

impl BTreeSchema {
    pub fn new(columns: Vec<BTreeColumnSchema>, storage: StorageConfig) -> TCResult<Self> {
        validate_columns(&columns)?;

        Ok(Self {
            storage,
            columns: Arc::new(columns),
        })
    }

    pub(super) fn validate_range(&self, bounds: &mut (Bound<Value>, Bound<Value>)) -> TCResult<()> {
        let column = &self.columns[0];
        for end in [&mut bounds.0, &mut bounds.1] {
            if let Bound::Included(value) | Bound::Excluded(value) = end
                && !crate::decode::normalize_column(&column.dtype, value)
            {
                return Err(invalid_column(0, value, column));
            }
        }

        Ok(())
    }

    pub(super) fn row(&self, row: Scalar) -> TCResult<Vec<Value>> {
        let value = Value::try_cast_from(row, |_| TCError::bad_request("expected a BTree row"))?;
        let mut key = key_fields(value, self.len(), self.columns[0].dtype != ValueType::Tuple);

        normalize_key(self.columns(), &mut key)?;
        Ok(key)
    }

    pub fn columns(&self) -> &[BTreeColumnSchema] {
        &self.columns
    }
}

impl<'en> en::IntoStream<'en> for BTreeSchema {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        Arc::unwrap_or_clone(self.columns).into_stream(encoder)
    }
}

impl TryFrom<Value> for BTreeSchema {
    type Error = tc_error::TCError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let Value::Tuple(columns) = value else {
            return Err(tc_error::TCError::bad_request(
                "expected BTree schema columns",
            ));
        };

        let columns = columns
            .into_iter()
            .map(BTreeColumnSchema::try_from)
            .collect::<Result<Vec<_>, _>>()?;

        Self::try_from(columns)
    }
}

impl TryFrom<Vec<BTreeColumnSchema>> for BTreeSchema {
    type Error = TCError;

    fn try_from(columns: Vec<BTreeColumnSchema>) -> TCResult<Self> {
        Self::new(columns, StorageConfig::default())
    }
}

impl Schema for BTreeSchema {
    type Error = TCError;
    type Value = Value;

    fn block_size(&self) -> usize {
        self.storage.block_size
    }

    fn len(&self) -> usize {
        self.columns.len()
    }

    fn order(&self) -> usize {
        self.storage.order
    }

    fn validate_prefix(&self, prefix: &[Value]) -> TCResult<()> {
        if prefix.is_empty() || prefix.len() > self.len() {
            return Err(tc_error::bad_request!(
                "BTree separator must contain 1..={} columns",
                self.len()
            ));
        }

        validate_key_columns(self.columns(), prefix)
    }

    fn validate_key(&self, key: &[Value]) -> TCResult<()> {
        if key.len() != self.len() {
            return Err(tc_error::bad_request!(
                "BTree keys must have arity {}",
                self.len()
            ));
        }

        self.validate_prefix(key)
    }
}
