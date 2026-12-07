//! Writable behavior belongs to the transactional Tensor base.

use fensor::{TensorElement, TensorFileEntry, TensorGeometry};
use freqfs::DirLock;
use futures::StreamExt;
use tc_error::{TCError, TCResult};

use super::access::TensorAccess;
use super::storage::TensorBase;
use crate::StorageContext;
use crate::persistence::storage::Store;

impl<Txn: StorageContext, T: TensorElement> TensorBase<Txn, T>
where
    Txn::File: TensorFileEntry<T>,
{
    pub(super) async fn from_values<E>(
        txn: &Txn,
        schema: super::TensorSchema,
        values: impl futures::Stream<Item = Result<T, E>> + Send,
    ) -> Result<Self, E>
    where
        E: From<TCError> + From<fensor::Error>,
    {
        let store = Store::create(txn.subcontext_unique().context().await?).await?;
        let native = fensor::Tensor::from_values(
            store.base().clone(),
            schema.into_native(),
            fensor::MAX_BLOCK_CAPACITY,
            values,
        )
        .await?;

        Ok(Self::from_native(native, store).await?)
    }

    pub(super) async fn from_sparse_entries<E>(
        txn: &Txn,
        schema: super::TensorSchema,
        entries: impl futures::Stream<Item = Result<(Vec<u64>, T), E>> + Send,
    ) -> Result<Self, E>
    where
        E: From<TCError> + From<fensor::Error>,
    {
        let store = Store::create(txn.subcontext_unique().context().await?).await?;
        let layout = schema.layout();
        let entries = entries.map(|entry| -> Result<_, E> {
            let (coord, value) = entry?;
            if value == T::ZERO {
                return Err(TCError::bad_request("sparse Tensor entries must be nonzero").into());
            }

            Ok((coord, value))
        });
        let native = fensor::Tensor::from_sparse_elements(
            store.base().clone(),
            schema.into_native(),
            layout,
            fensor::MAX_BLOCK_CAPACITY,
            entries,
        )
        .await?;

        Ok(Self::from_native(native, store).await?)
    }
}

impl<Txn: StorageContext, T: TensorElement> crate::CopyFrom<&TensorAccess<Txn, T>>
    for TensorBase<Txn, T>
where
    Txn::File: TensorFileEntry<T>,
{
    type Txn = Txn;

    async fn copy_from(
        txn: &Txn,
        dir: DirLock<Txn::File>,
        source: &TensorAccess<Txn, T>,
    ) -> TCResult<Self> {
        let expression = source.expression(txn.id()).await?;
        super::TensorSchema::validate_geometry(expression.shape(), expression.layout())?;
        let store = Store::create(dir).await?;
        let native = fensor::Tensor::copy_from(
            store.base().clone(),
            &expression,
            expression.layout(),
            fensor::MAX_BLOCK_CAPACITY,
        )
        .await?;

        Self::from_native(native, store).await
    }
}
