use destream::{de, en};
use safecast::{CastFrom, TryCastFrom};
use tc_error::{TCError, TCResult};
use tc_value::{Value, ValueType};

use super::file::BTreeBase;
use super::{BTree, BTreeColumnSchema, BTreeSchema};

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

impl<Txn: crate::StorageContext> de::FromStream for BTree<Txn> {
    type Context = Txn;

    async fn from_stream<D: de::Decoder>(txn: Txn, decoder: &mut D) -> Result<Self, D::Error> {
        let mut payload = decoder.open_container(de::Kind::Seq, None).await?;
        if payload.slot() == de::Slot::End {
            return Err(de::Error::custom("BTree payload must be [schema, rows]"));
        }

        let schema = Vec::<BTreeColumnSchema>::from_stream((), decoder).await?;
        decoder.finish_child(&mut payload).await?;
        if payload.slot() == de::Slot::End {
            return Err(de::Error::custom("BTree payload must be [schema, rows]"));
        }

        let native_schema = BTreeSchema::try_from(schema).map_err(de::Error::custom)?;
        let tree = BTreeBase::unpublished(
            txn.subcontext_unique()
                .context()
                .await
                .map_err(de::Error::custom)?,
            native_schema,
        )
        .await
        .map_err(de::Error::custom)?;

        let mut rows = decoder.open_container(de::Kind::Seq, None).await?;
        while rows.slot() != de::Slot::End {
            let value = Value::from_stream((), decoder).await?;
            tree.load_literal_row(value)
                .await
                .map_err(de::Error::custom)?;

            decoder.finish_child(&mut rows).await?;
        }

        decoder.finish_child(&mut payload).await?;
        if payload.slot() != de::Slot::End {
            <de::IgnoredAny as de::FromStream>::from_stream((), decoder).await?;
            return Err(de::Error::custom("BTree payload must be [schema, rows]"));
        }

        tree.finish_creation().await.map_err(de::Error::custom)?;
        Ok(Self::File(tree))
    }
}
