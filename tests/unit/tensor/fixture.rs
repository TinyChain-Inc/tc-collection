use fensor::{TensorElement, TensorFileEntry};
use freqfs::DirLock;
use tc_error::TCResult;

use super::{Tensor, TensorAccess, TensorBase, TensorSchema};
use crate::StorageContext;
#[cfg(feature = "benchmarks")]
use crate::persistence::storage::Store;

pub(crate) async fn create<Txn: StorageContext>(
    dir: DirLock<Txn::File>,
    schema: TensorSchema,
    capacity: usize,
) -> TCResult<Tensor<Txn>> {
    Tensor::create_with_capacity(dir, schema, capacity).await
}

pub(crate) async fn dense<Txn, T>(
    txn: &Txn,
    shape: Vec<u64>,
    values: Vec<T>,
) -> TCResult<Tensor<Txn>>
where
    Txn: StorageContext,
    Txn::File: TensorFileEntry<T>,
    T: TensorElement,
    Tensor<Txn>: From<TensorAccess<Txn, T>>,
{
    let schema = TensorSchema::new(T::dtype(), shape.into(), None)?;
    let values = futures::stream::iter(values.into_iter().map(Ok::<_, tc_error::TCError>));
    let owner = TensorBase::from_values(txn, schema, values).await?;
    Ok(TensorAccess::from_base(owner).into())
}

#[cfg(feature = "benchmarks")]
pub(crate) async fn publish_native<Txn, T>(
    native: fensor::Tensor<Txn::File, T>,
    store: std::sync::Arc<Store<Txn::File>>,
) -> TCResult<()>
where
    Txn: StorageContext,
    Txn::File: TensorFileEntry<T>,
    T: TensorElement,
{
    TensorBase::<Txn, T>::from_native(native, store).await?;
    Ok(())
}
