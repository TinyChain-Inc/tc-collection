use std::fmt;

use destream::{
    de::{self, FromStream},
    en,
};
use futures::{Stream, TryStreamExt};
use number_general::{NumberClass, NumberInstance, NumberType};
use tc_error::TCResult;
use tc_value::{Value, ValueType};

use crate::{
    BTreeColumnSchema, Collection, CollectionType,
    btree::{BTree, schema as btree_schema},
    table::{Table, schema as table_schema},
    tensor::Tensor,
};

impl CollectionType {
    /// Encode the payload of an authored collection from its schema and logical rows.
    pub fn encode_rows<'en, E: en::Encoder<'en>>(
        self,
        schema: Value,
        rows: impl Stream<Item = TCResult<Value>> + Send + 'en,
        encoder: E,
    ) -> Result<E::Ok, E::Error> {
        match self {
            Self::Tensor(_) => crate::tensor::encode_rows(schema, rows, encoder),
            Self::BTree(_) | Self::Table(_) => encode_payload(schema, rows, encoder),
        }
    }
}

// JSON integer tokens carry neither width nor signedness, and real tokens
// arrive as f64. Recover the declared representation without changing the value.
pub(crate) fn normalize_column(expected: &ValueType, value: &mut Value) -> bool {
    if expected.accepts(&value.class()) {
        return true;
    }

    let (ValueType::Number(dtype), Value::Number(number)) = (expected, value) else {
        return false;
    };

    if matches!(
        (dtype, number.class()),
        (
            NumberType::Int(_) | NumberType::UInt(_),
            NumberType::Int(_) | NumberType::UInt(_)
        ) | (NumberType::Float(_), NumberType::Float(_))
    ) && let Ok(restored) = dtype.try_cast(*number)
        && restored == *number
    {
        *number = restored;
        return true;
    }

    false
}

/// Encode the logical payload, propagating source failures as encoding errors.
pub(crate) fn encode_payload<'en, E, S, I, R, Err>(
    schema: S,
    rows: I,
    encoder: E,
) -> Result<E::Ok, E::Error>
where
    E: en::Encoder<'en>,
    S: en::IntoStream<'en> + 'en,
    I: Stream<Item = Result<R, Err>> + Send + 'en,
    R: en::IntoStream<'en> + Send + 'en,
    Err: fmt::Display + 'en,
{
    en::IntoStream::into_stream((schema, FallibleRows(rows)), encoder)
}

struct FallibleRows<S>(S);

impl<'en, S, R, Err> en::IntoStream<'en> for FallibleRows<S>
where
    S: Stream<Item = Result<R, Err>> + Send + 'en,
    R: en::IntoStream<'en> + Send + 'en,
    Err: fmt::Display + 'en,
{
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        encoder.try_encode_seq_stream(self.0.map_err(en::Error::custom))
    }
}

/// A cursor over the rows of a logical `[schema, rows]` payload.
pub(crate) struct Rows {
    payload: de::Container,
    rows: de::Container,
}

/// A storage-independent cursor over BTree keys or Table rows.
pub struct RowReader {
    rows: Rows,
    schema: RowSchema,
}

// RowReader shares the same framing for both collections. Keep the schema kind
// because a tuple can be one BTree key value, while a Table tuple holds fields.
enum RowSchema {
    BTree(Vec<BTreeColumnSchema>),
    Table {
        key_width: usize,
        dtypes: Vec<ValueType>,
    },
}

impl RowReader {
    pub async fn open<D: de::Decoder>(
        class: CollectionType,
        decoder: &mut D,
    ) -> Result<(Value, Self), D::Error> {
        let (schema, rows, row_schema) = match class {
            CollectionType::BTree(_) => {
                let (columns, rows) = Rows::open::<Vec<BTreeColumnSchema>, _>(decoder).await?;
                btree_schema::validate_columns(&columns).map_err(de::Error::custom)?;
                let schema = Value::Tuple(columns.iter().cloned().map(Value::from).collect());
                (schema, rows, RowSchema::BTree(columns))
            }
            CollectionType::Table(_) => {
                let (schema, rows) = Rows::open::<Value, _>(decoder).await?;
                let (key_width, dtypes) =
                    table_schema::row_schema(&schema).map_err(de::Error::custom)?;

                (schema, rows, RowSchema::Table { key_width, dtypes })
            }
            CollectionType::Tensor(_) => {
                return Err(de::Error::custom("expected a BTree or Table payload"));
            }
        };

        Ok((
            schema,
            Self {
                rows,
                schema: row_schema,
            },
        ))
    }

    pub fn key_width(&self) -> Option<usize> {
        match &self.schema {
            RowSchema::Table { key_width, .. } => Some(*key_width),
            RowSchema::BTree(_) => None,
        }
    }

    pub async fn next<D: de::Decoder>(
        &mut self,
        decoder: &mut D,
    ) -> Result<Option<Value>, D::Error> {
        use de::Error as _;

        let Some(mut row) = self.rows.next(decoder).await? else {
            return Ok(None);
        };

        match &self.schema {
            RowSchema::BTree(columns) => btree_schema::normalize_row(columns, &mut row),
            RowSchema::Table { dtypes, .. } => {
                let Value::Tuple(fields) = &mut row else {
                    return Err(D::Error::custom("Table row must be a tuple"));
                };

                table_schema::normalize_row(fields, dtypes)
            }
        }
        .map_err(de::Error::custom)?;

        Ok(Some(row))
    }

    pub async fn finish<D: de::Decoder>(self, decoder: &mut D) -> Result<(), D::Error> {
        self.rows.finish(decoder).await
    }
}

impl Rows {
    pub(crate) async fn open<S: de::FromStream<Context = ()>, D: de::Decoder>(
        decoder: &mut D,
    ) -> Result<(S, Self), D::Error> {
        let (schema, payload) = Self::open_payload(decoder).await?;
        let rows = Self::open_rows(payload, decoder).await?;
        Ok((schema, rows))
    }

    pub(crate) async fn open_payload<S: de::FromStream<Context = ()>, D: de::Decoder>(
        decoder: &mut D,
    ) -> Result<(S, de::Container), D::Error> {
        let mut payload = decoder.open_container(de::Kind::Seq, None).await?;
        require_field::<D::Error>(&payload)?;
        let schema = S::from_stream((), decoder).await?;
        decoder.finish_child(&mut payload).await?;
        require_field::<D::Error>(&payload)?;
        Ok((schema, payload))
    }

    pub(crate) async fn open_rows<D: de::Decoder>(
        payload: de::Container,
        decoder: &mut D,
    ) -> Result<Self, D::Error> {
        let rows = decoder.open_container(de::Kind::Seq, None).await?;
        Ok(Self { payload, rows })
    }

    async fn next<T: de::FromStream<Context = ()>, D: de::Decoder>(
        &mut self,
        decoder: &mut D,
    ) -> Result<Option<T>, D::Error> {
        if self.at_end() {
            return Ok(None);
        }

        let row = T::from_stream((), decoder).await?;
        self.finish_row(decoder).await?;
        Ok(Some(row))
    }

    pub(crate) fn into_values<D: de::Decoder>(
        self,
        decoder: &mut D,
    ) -> futures::stream::BoxStream<'_, tc_error::TCResult<Value>> {
        use futures::StreamExt;

        // Keep the decoder's polling frame at the wire boundary.
        futures::stream::try_unfold((self, decoder), |(mut rows, decoder)| async move {
            if let Some(value) = rows
                .next(decoder)
                .await
                .map_err(tc_error::TCError::bad_request)?
            {
                Ok(Some((value, (rows, decoder))))
            } else {
                rows.finish(decoder)
                    .await
                    .map_err(tc_error::TCError::bad_request)?;

                Ok(None)
            }
        })
        .boxed()
    }

    pub(crate) fn at_end(&self) -> bool {
        self.rows.slot() == de::Slot::End
    }

    pub(crate) async fn finish_row<D: de::Decoder>(
        &mut self,
        decoder: &mut D,
    ) -> Result<(), D::Error> {
        decoder.finish_child(&mut self.rows).await
    }

    /// Finish the payload and verify that it contains exactly two fields.
    pub(crate) async fn finish<D: de::Decoder>(self, decoder: &mut D) -> Result<(), D::Error> {
        Self::finish_payload(self.payload, decoder).await
    }

    pub(crate) async fn finish_payload<D: de::Decoder>(
        mut payload: de::Container,
        decoder: &mut D,
    ) -> Result<(), D::Error> {
        decoder.finish_child(&mut payload).await?;
        if payload.slot() != de::Slot::End {
            return Err(de::Error::custom("unexpected collection payload field"));
        }

        Ok(())
    }
}

pub(crate) fn require_field<E: de::Error>(sequence: &de::Container) -> Result<(), E> {
    if sequence.slot() == de::Slot::End {
        Err(E::custom("expected sequence element is missing"))
    } else {
        Ok(())
    }
}

/// Decode one collection payload after the universal state visitor identifies its class.
pub async fn decode_collection<Txn, D>(
    class: CollectionType,
    txn: Txn,
    decoder: &mut D,
) -> Result<Collection<Txn>, D::Error>
where
    Txn: crate::StorageContext,
    D: de::Decoder,
{
    match class {
        CollectionType::BTree(_) => BTree::<Txn>::from_stream(txn, decoder)
            .await
            .map(Collection::from),
        CollectionType::Table(_) => Table::<Txn>::from_stream(txn, decoder)
            .await
            .map(Collection::from),
        CollectionType::Tensor(_) => Tensor::<Txn>::from_stream(txn, decoder)
            .await
            .map(Collection::Tensor),
    }
}
