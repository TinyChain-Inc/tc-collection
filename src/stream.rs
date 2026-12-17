use std::future::Future;
use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

use futures::{
    StreamExt, TryStreamExt,
    stream::{self, BoxStream},
};
use tc_value::Value;

mod overlay;

pub(crate) use overlay::Overlay;

pub(crate) type ReadPermit = txn_lock::semaphore::PermitRead<txn_lock::set::Range<Vec<Value>>>;

/// Flatten owned batches after the native read has released its guards.
pub(crate) fn batches<T, K, F>(
    mut read: impl FnMut(Option<K>) -> F + Send + 'static,
) -> BoxStream<'static, io::Result<T>>
where
    F: Future<Output = io::Result<Option<(Vec<T>, K)>>> + Send + 'static,
    T: Send + 'static,
    K: Send + 'static,
{
    stream::try_unfold(None, move |after| {
        let batch = read(after);
        // The native read future contains inline keys and can be large.
        // Keep it out of the polling frame of the merged collection stream.
        Box::pin(async move {
            Ok::<_, io::Error>(
                batch
                    .await?
                    .map(|(items, next)| (stream::iter(items.into_iter().map(Ok)), Some(next))),
            )
        })
    })
    .try_flatten()
    .boxed()
}

/// A pull-driven stream which owns the guard that makes its items valid.
///
/// The stream is dropped before the guard, so blocked transactional work is
/// notified only after no further item can be polled. The first error terminates
/// the stream and releases its guards immediately.
pub struct GuardedStream<T, Guard> {
    stream: Option<BoxStream<'static, T>>,
    guard: Option<Guard>,
}

impl<T, Guard> GuardedStream<T, Guard> {
    pub(crate) fn new(stream: BoxStream<'static, T>, guard: Guard) -> Self {
        Self {
            stream: Some(stream),
            guard: Some(guard),
        }
    }

    /// Transform the contents while keeping termination cleanup outside the transform.
    pub(crate) fn map_stream<U>(
        self,
        map: impl FnOnce(BoxStream<'static, T>) -> BoxStream<'static, U>,
    ) -> GuardedStream<U, Guard> {
        GuardedStream {
            stream: self.stream.map(map),
            guard: self.guard,
        }
    }
}

impl<T, E, Guard: Unpin> futures::Stream for GuardedStream<Result<T, E>, Guard> {
    type Item = Result<T, E>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let result = match self.stream.as_mut() {
            Some(stream) => stream.as_mut().poll_next(cx),
            None => return Poll::Ready(None),
        };

        if matches!(result, Poll::Ready(None | Some(Err(_)))) {
            self.stream = None;
            self.guard = None;
        }

        result
    }
}
