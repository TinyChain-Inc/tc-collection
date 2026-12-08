use async_hash::{Hash, SequenceHash, Sha256};
use futures::TryStreamExt;
use number_general::Number;
use tc_error::TCResult;
use tc_ir::Sha256Hash;

pub(super) async fn blocks<T>(mut blocks: fensor::ValueBlockStream<'_, T>) -> TCResult<Sha256Hash>
where
    T: Copy + Default + PartialEq + Into<Number> + Send,
{
    let mut digest = SequenceHash::<Sha256>::default();
    let zero = T::default();
    let zero_hash = Hash::<Sha256>::hash(zero.into());
    let mut remaining = 128;
    while let Some(values) = blocks.try_next().await? {
        tokio::task::coop::consume_budget().await;
        for value in values {
            let hash = if value == zero {
                zero_hash
            } else {
                Hash::<Sha256>::hash(value.into())
            };

            digest.update_hash(&hash);
            remaining -= 1;
            if remaining == 0 {
                tokio::task::yield_now().await;
                remaining = 128;
            }
        }
    }

    Ok(digest.finish())
}

#[cfg(test)]
#[path = "../../tests/unit/tensor/hash.rs"]
mod tests;
