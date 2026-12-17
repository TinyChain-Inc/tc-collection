use number_general::Number;
use pathlink::PathSegment;
use safecast::TryCastFrom;
use tc_error::{TCError, TCResult};
use tc_ir::{Handler, Map, PostHandler, Route, Scalar, Transaction};
use tc_value::Value;

use crate::btree::BTree;
use crate::table::PersistentTable;
use crate::tensor::Tensor;
use crate::{BTreeType, Collection, StorageContext, TableType, TensorType};

/// The minimal conversion boundary required by collection route handlers.
///
/// Implementations live in the caller's state crate so collection code never
/// depends on a particular universal state representation.
pub trait CollectionState:
    tc_ir::StateInstance<Transaction = Self::Txn>
    + Clone
    + Send
    + 'static
    + From<Scalar>
    + From<Collection<Self::Txn>>
    + From<crate::table::Table<Self::Txn>>
    + From<Value>
    + From<u64>
{
    type Txn: crate::StorageContext;

    fn into_scalar(self) -> TCResult<Scalar>;
    fn into_value(self) -> TCResult<Value>;
    fn into_tuple(self) -> TCResult<Vec<Self>>;

    fn into_tensor(self) -> TCResult<Tensor<Self::Txn>>;

    /// Inspect an embedded number without consuming or coercing this value.
    fn as_number(&self) -> Option<Number>;

    fn is_none(&self) -> bool;
}

/// Select a collection class handler beneath the native state namespace.
pub fn route_class<'a, S: CollectionState>(
    path: &[PathSegment],
) -> Option<Box<dyn Handler<'a, S> + 'a>>
where
    Collection<S::Txn>: TryCastFrom<S>,
{
    let matches = |class: pathlink::PathLabel| {
        path.iter()
            .map(PathSegment::as_str)
            .eq(class[1..].iter().copied())
    };

    if matches(crate::class::BTREE_PATH) {
        Some(Box::new(BTreeType))
    } else if matches(crate::class::TABLE_PATH) {
        Some(Box::new(TableType))
    } else {
        TensorType.route(path)
    }
}

fn copy_args<S: CollectionState>(mut params: Map<S>) -> TCResult<(Value, Collection<S::Txn>)>
where
    Collection<S::Txn>: TryCastFrom<S>,
{
    let schema = params.remove("schema");
    let source = params.remove("source");
    let (Some(schema), Some(source), true) = (schema, source, params.is_empty()) else {
        return Err(TCError::bad_request(
            "row copying requires schema and source",
        ));
    };

    let source = Collection::try_cast_from(source, |_| {
        TCError::bad_request("expected a BTree or Table source")
    })?;

    Ok((schema.into_value()?, source))
}

fn require_new_key(inserted: bool) -> TCResult<()> {
    if inserted {
        Ok(())
    } else {
        Err(TCError::bad_request(
            "multiple source rows map to one destination key",
        ))
    }
}

macro_rules! copy_rows {
    ($class:ty, $owner:ident) => {
        impl<'a, S: CollectionState> Handler<'a, S> for $class
        where
            Collection<S::Txn>: TryCastFrom<S>,
        {
            fn post<'txn>(self: Box<Self>) -> Option<PostHandler<'a, 'txn, S>>
            where
                'txn: 'a,
            {
                Some(Box::new(|txn, params| {
                    Box::pin(async move {
                        let (schema, source) = copy_args(params)?;
                        let schema = schema.try_into()?;
                        let rows = source.rows(txn.id()).await?;
                        let dir = txn.create_dir().await?;
                        let result =
                            $owner::<S::Txn>::from_rows(dir, schema, rows, require_new_key).await?;

                        Ok(S::from(Collection::from(result)))
                    })
                }))
            }
        }
    };
}

copy_rows!(BTreeType, BTree);
copy_rows!(TableType, PersistentTable);

#[cfg(test)]
#[path = "../tests/unit/route/tests.rs"]
mod tests;
