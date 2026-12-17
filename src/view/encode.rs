use destream::en::{self, EncodeMap};
use tc_value::class::NativeClass;

use super::{CollectionView, RowView};
use crate::{BTreeType, TableType, TensorType};

impl<'en, S: en::IntoStream<'en> + 'en> en::IntoStream<'en> for RowView<S> {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        let (schema, rows) = self.into_parts();
        crate::encode_payload(schema, rows, encoder)
    }
}

impl<'en> en::IntoStream<'en> for CollectionView {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        let mut map = encoder.encode_map(Some(1))?;
        match self {
            Self::BTree(view) => map.encode_entry(BTreeType.path().to_string(), view)?,
            Self::Table(view) => map.encode_entry(TableType.path().to_string(), view)?,
            Self::Tensor(tensor) => map.encode_entry(TensorType.path().to_string(), tensor)?,
        }

        map.end()
    }
}
