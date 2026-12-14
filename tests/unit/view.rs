use std::sync::{Arc, Weak};

use destream::en::{Encoder, IntoStream};
use futures::{Stream, StreamExt, TryStreamExt, stream};
use tc_error::TCError;
use tc_value::Value;

use super::CollectionView;

impl CollectionView {
    // Check the storage error before the wire encoder projects its diagnostics.
    pub(crate) async fn next_error_for_test(&mut self) -> TCError {
        match self {
            Self::BTree(view) => view.rows.try_next().await.unwrap_err(),
            Self::Table(view) => view.rows.try_next().await.unwrap_err(),
            Self::Tensor(_) => unreachable!("row view fixture"),
        }
    }
}

#[tokio::test]
async fn collection_encoding_propagates_a_late_row_error() {
    const ROW: &str = "a valid collection row";

    struct Payload(Arc<()>);

    impl<'en> IntoStream<'en> for Payload {
        fn into_stream<E: Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
            let rows = stream::iter([
                Ok(Value::from(ROW)),
                Err(TCError::bad_gateway("row failed")),
            ])
            .chain(stream::poll_fn(|_| {
                panic!("row source polled after its error")
            }))
            .map(move |row| {
                let _ = &self.0;
                row
            });

            crate::encode_payload(Vec::<u64>::new(), rows, encoder)
        }
    }

    async fn check<B: AsRef<[u8]>, E>(
        mut encoded: impl Stream<Item = Result<B, E>> + Unpin,
        lease: Weak<()>,
    ) {
        let mut prefix = Vec::new();
        while let Ok(bytes) = encoded.next().await.expect("expected a source error") {
            prefix.extend_from_slice(bytes.as_ref());
        }

        assert!(
            prefix
                .windows(ROW.len())
                .any(|bytes| bytes == ROW.as_bytes())
        );

        assert!(lease.upgrade().is_none());
    }

    let owned = Arc::new(());
    let lease = Arc::downgrade(&owned);
    check(destream_json::encode(Payload(owned)).unwrap(), lease).await;

    let owned = Arc::new(());
    let lease = Arc::downgrade(&owned);
    check(tbon::en::encode(Payload(owned)).unwrap(), lease).await;
}
