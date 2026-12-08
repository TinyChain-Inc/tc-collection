use number_general::Number;
use tc_error::TCResult;
use tc_ir::{Map, Scalar};
use tc_value::Value;

use crate::Collection;
use crate::tensor::Tensor;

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
    fn into_map(self) -> TCResult<Map<Self>>;

    fn into_tensor(self) -> TCResult<Tensor<Self::Txn>>;

    /// Inspect an embedded number without consuming or coercing this value.
    fn as_number(&self) -> Option<Number>;

    fn is_none(&self) -> bool;
}

#[cfg(test)]
#[path = "../tests/unit/route/tests.rs"]
mod tests;
