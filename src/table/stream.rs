use std::pin::Pin;
use std::task::{Context, Poll};

use b_table::Row;
use futures::stream::{BoxStream, StreamExt, TryStreamExt};
use tc_value::Value;

pub(super) type RowStream = BoxStream<'static, Result<Row<Value>, std::io::Error>>;

/// A transactional read-permit-bound stream of table rows.
///
/// The read permit keeps the snapshot coherent until EOF, the first error,
/// or drop. Shared guarded-stream cleanup releases the source before the permit.
/// Limits and validated column projections are applied lazily.
pub struct Rows {
    stream:
        crate::stream::GuardedStream<Result<Row<Value>, std::io::Error>, crate::stream::ReadPermit>,
}

impl Rows {
    pub(super) fn new(stream: RowStream, permit: crate::stream::ReadPermit) -> Self {
        Self {
            stream: crate::stream::GuardedStream::new(stream, permit),
        }
    }

    pub(super) async fn try_count(mut self) -> std::io::Result<u64> {
        let mut count = 0;
        while self.try_next().await?.is_some() {
            count += 1;
        }

        Ok(count)
    }

    pub(super) async fn try_is_empty(mut self) -> std::io::Result<bool> {
        Ok(self.try_next().await?.is_none())
    }

    /// Cap this stream to at most `n` rows.
    ///
    /// This is a lazy `take(n)` transform — no rows are consumed until the
    /// returned `Rows` is polled.
    pub fn limit(self, n: u64) -> Self {
        let n = n.try_into().unwrap_or(usize::MAX);
        Self {
            stream: self.stream.map_stream(|stream| stream.take(n).boxed()),
        }
    }

    // TableSchema guarantees unique, in-bounds positions for these rows.
    pub(super) fn project(self, indices: Vec<usize>) -> Self {
        Self {
            stream: self.stream.map_stream(|stream| {
                stream
                    .map_ok(move |mut row| {
                        indices
                            .iter()
                            .map(|&i| std::mem::take(&mut row[i]))
                            .collect()
                    })
                    .boxed()
            }),
        }
    }
}

impl futures::Stream for Rows {
    type Item = Result<Row<Value>, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.stream).poll_next(cx)
    }
}
