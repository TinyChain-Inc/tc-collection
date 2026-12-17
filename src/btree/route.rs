use std::ops::Bound;

use number_general::Number;
use pathlink::PathSegment;
use safecast::TryCastInto;
use tc_error::{TCError, TCResult};
use tc_ir::{Id, Map, Scalar};
use tc_value::Value;

use super::BTree;
use crate::{Collection, CollectionState};

struct BTreeHandler<'a, Txn: crate::StorageContext>(&'a BTree<Txn>);
struct Contains<'a, Txn: crate::StorageContext>(&'a BTree<Txn>);
struct Count<'a, Txn: crate::StorageContext>(&'a BTree<Txn>);
struct IsEmpty<'a, Txn: crate::StorageContext>(&'a BTree<Txn>);

impl<S, Txn> tc_ir::Route<S> for BTree<Txn>
where
    S: CollectionState<Txn = Txn>,
    Txn: crate::StorageContext,
{
    fn route<'a>(&'a self, path: &[PathSegment]) -> Option<Box<dyn tc_ir::Handler<'a, S> + 'a>> {
        match path {
            [] => Some(Box::new(BTreeHandler(self))),
            [segment] => match segment.as_str() {
                "contains" => Some(Box::new(Contains(self))),
                "count" => Some(Box::new(Count(self))),
                "is_empty" => Some(Box::new(IsEmpty(self))),
                _ => None,
            },
            _ => None,
        }
    }
}

impl<Txn: crate::StorageContext> BTree<Txn> {
    fn slice_from_key(&self, key: Scalar) -> TCResult<Self> {
        if matches!(key, Scalar::Value(Value::None)) {
            if self.is_persistent() {
                self.slice((Bound::Unbounded, Bound::Unbounded), false)
            } else {
                Ok(self.clone())
            }
        } else {
            let Scalar::Map(mut map) = key else {
                return Err(TCError::bad_request("expected a BTree slice selector map"));
            };

            let start = take_bound(&mut map, "start", Bound::Included)?;
            let end = take_bound(&mut map, "end", Bound::Excluded)?;
            let reverse_id: Id = "reverse".parse().expect("fixed selector field");
            let reverse = match map.remove(&reverse_id) {
                None => false,
                Some(Scalar::Value(Value::Number(Number::Bool(reverse)))) => reverse.into(),
                Some(other) => {
                    return Err(TCError::bad_request(format!(
                        "expected BTree reverse boolean, found {other:?}"
                    )));
                }
            };

            if let Some(field) = map.keys().next() {
                return Err(TCError::bad_request(format!(
                    "unknown BTree slice field: {field}"
                )));
            }

            self.slice((start, end), reverse)
        }
    }
}

fn take_bound(
    map: &mut Map<Scalar>,
    name: &str,
    bound: fn(Value) -> Bound<Value>,
) -> TCResult<Bound<Value>> {
    let id: Id = name.parse().expect("fixed selector field");
    match map.remove(&id) {
        None | Some(Scalar::Value(Value::None)) => Ok(Bound::Unbounded),
        Some(value) => value
            .try_cast_into(|value| {
                TCError::bad_request(format!("invalid BTree {name} bound: {value:?}"))
            })
            .map(bound),
    }
}

impl<'a, S, Txn> tc_ir::Handler<'a, S> for BTreeHandler<'a, Txn>
where
    S: CollectionState<Txn = Txn>,
    Txn: crate::StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_txn, key| {
            Box::pin(async move {
                self.0
                    .slice_from_key(key)
                    .map(|view| S::from(Collection::from(view)))
            })
        }))
    }

    fn put<'txn>(self: Box<Self>) -> Option<tc_ir::PutHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key, row| {
            Box::pin(async move {
                if !matches!(key, Scalar::Value(Value::None)) {
                    return Err(TCError::bad_request("BTree insert expects a null key"));
                }

                let key = self.0.schema().row(row.into_scalar()?)?;
                self.0
                    .insert_row(txn, key)
                    .await
                    .map_err(|error| txn.storage_error(error))
            })
        }))
    }

    fn delete<'txn>(self: Box<Self>) -> Option<tc_ir::DeleteHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| {
            Box::pin(async move {
                let key = self.0.schema().row(key)?;
                self.0
                    .delete_row(txn, key)
                    .await
                    .map_err(|error| txn.storage_error(error))
            })
        }))
    }
}

impl<'a, S, Txn> tc_ir::Handler<'a, S> for Contains<'a, Txn>
where
    S: CollectionState<Txn = Txn>,
    Txn: crate::StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| {
            Box::pin(async move {
                let key = self.0.schema().row(key)?;
                Ok(S::from(Value::from(
                    self.0.contains_row(txn.id(), &key).await?,
                )))
            })
        }))
    }
}

impl<'a, S, Txn> tc_ir::Handler<'a, S> for Count<'a, Txn>
where
    S: CollectionState<Txn = Txn>,
    Txn: crate::StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| {
            Box::pin(async move {
                let view = self.0.slice_from_key(key)?;
                Ok(S::from(Value::from(view.count(txn.id()).await?)))
            })
        }))
    }
}

impl<'a, S, Txn> tc_ir::Handler<'a, S> for IsEmpty<'a, Txn>
where
    S: CollectionState<Txn = Txn>,
    Txn: crate::StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| {
            Box::pin(async move {
                let view = self.0.slice_from_key(key)?;
                Ok(S::from(Value::from(view.is_empty(txn.id()).await?)))
            })
        }))
    }
}
