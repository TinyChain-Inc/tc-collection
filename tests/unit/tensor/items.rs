use futures::{FutureExt, StreamExt, TryStreamExt, channel::oneshot, stream, stream::BoxStream};
use number_general::{Number, UIntType};
use tc_error::TCResult;
use tc_value::NumberType;

use super::{TensorItem, TensorItems};

fn pause_after_first<T: Send + 'static>(
    first: T,
    second: T,
    tail: Vec<T>,
) -> (oneshot::Sender<()>, BoxStream<'static, TCResult<T>>) {
    let (resume, wait) = oneshot::channel();
    let elements = stream::iter([Ok(first)])
        .chain(stream::once(async move {
            wait.await.expect("test resumed the source");
            Ok(second)
        }))
        .chain(stream::iter(tail.into_iter().map(Ok)))
        .boxed();

    (resume, elements)
}

#[tokio::test]
async fn dense_slice_survives_dropping_a_pending_next() {
    let (resume, values) =
        pause_after_first(1u64.into(), 2u64.into(), vec![3u64.into(), 4u64.into()]);
    let mut slices = TensorItems::dense(NumberType::UInt(UIntType::U64), vec![2, 2], values)
        .into_items(None, 1024)
        .map_err(|failure| failure.0)
        .unwrap();

    assert!(slices.try_next().now_or_never().is_none());
    resume.send(()).unwrap();

    for expected in [[1u64, 2], [3, 4]] {
        let Some(TensorItem::Dense(slice)) = slices.try_next().await.unwrap() else {
            panic!("expected a dense slice");
        };

        assert_eq!(slice.shape(), &[2]);
        for (index, value) in expected.into_iter().enumerate() {
            assert_eq!(slice.get(index), Some(Number::from(value)));
        }
    }

    assert!(slices.try_next().await.unwrap().is_none());
}

#[tokio::test]
async fn sparse_block_survives_dropping_a_pending_next() {
    let (resume, entries) = pause_after_first(
        (vec![0, 0], 5u64.into()),
        (vec![0, 1], 6u64.into()),
        vec![(vec![1, 1], 7u64.into())],
    );

    let mut blocks = TensorItems::sparse(NumberType::UInt(UIntType::U64), vec![2, 2], 0, entries)
        .into_items(Some(false), 1024)
        .map_err(|failure| failure.0)
        .unwrap();

    assert!(blocks.try_next().now_or_never().is_none());
    resume.send(()).unwrap();

    for (prefix, expected) in [[5u64, 6], [0, 7]].into_iter().enumerate() {
        let Some(TensorItem::Sparse(key, Some(block))) = blocks.try_next().await.unwrap() else {
            panic!("expected a sparse key and block");
        };

        assert_eq!(key, [prefix as u64]);
        assert_eq!(block.shape(), &[2]);
        for (index, value) in expected.into_iter().enumerate() {
            assert_eq!(block.get(index), Some(Number::from(value)));
        }
    }

    assert!(blocks.try_next().await.unwrap().is_none());
}
