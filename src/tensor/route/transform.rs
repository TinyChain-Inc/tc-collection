//! Transform Tensor terminal handlers.

use tc_error::{TCError, TCResult};

use super::super::{
    Tensor,
    schema::{dimension, dtype},
};
use super::{no_parameters, optional, parameter, shape, state};
use crate::{CollectionState, CopyFrom, StorageContext};

fn axes<S: CollectionState>(state: S) -> TCResult<Vec<usize>> {
    super::axes(state, dimension)
}

pub(super) struct Matmul<'a, Txn: StorageContext>(pub(super) &'a Tensor<Txn>);

impl<'a, S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, S>
    for Matmul<'a, Txn>
{
    fn post<'txn>(self: Box<Self>) -> Option<tc_ir::PostHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, mut params| {
            Box::pin(async move {
                let right = parameter(&mut params, "r")?.into_tensor()?;
                no_parameters(&params)?;
                Ok(state(self.0.matmul(txn.id(), &right).await?))
            })
        }))
    }
}

macro_rules! get_handler {
    ($handler:ident, |$state:ident, $tensor:ident, $txn:ident, $key:ident| $body:block) => {
        pub(super) struct $handler<'a, Txn: StorageContext>(pub(super) &'a Tensor<Txn>);

        impl<'a, $state: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, $state>
            for $handler<'a, Txn>
        {
            fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, $state>>
            where
                'txn: 'a,
            {
                Some(Box::new(move |$txn, $key| {
                    Box::pin(async move {
                        let $tensor = self.0;
                        $body
                    })
                }))
            }
        }
    };
}

get_handler!(Reshape, |S, tensor, _txn, key| {
    Ok(state(tensor.clone().reshape(shape(S::from(key))?)?))
});

get_handler!(Broadcast, |S, tensor, _txn, key| {
    Ok(state(tensor.clone().broadcast(shape(S::from(key))?)?))
});

get_handler!(ExpandDims, |S, tensor, _txn, key| {
    let key = S::from(key);
    let axes = if key.is_none() {
        vec![tensor.shape().len()]
    } else {
        axes(key)?
    };

    Ok(state(tensor.clone().unsqueeze(axes.into_iter().collect())?))
});

get_handler!(Squeeze, |S, tensor, _txn, key| {
    Ok(state(
        tensor
            .clone()
            .squeeze(axes(S::from(key))?.into_iter().collect())?,
    ))
});

get_handler!(Flip, |S, tensor, _txn, key| {
    let axes = axes(S::from(key))?;
    let [axis] = axes.as_slice() else {
        return Err(TCError::bad_request("flip requires exactly one axis"));
    };

    Ok(state(tensor.clone().flip(*axis)?))
});

get_handler!(Cast, |S, tensor, txn, key| {
    let dtype = dtype(S::from(key).into_value()?)?;
    Ok(state(tensor.cast(txn.id(), dtype).await?))
});

pub(super) struct Transpose<'a, Txn: StorageContext>(pub(super) &'a Tensor<Txn>);

impl<'a, S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, S>
    for Transpose<'a, Txn>
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key| {
            Box::pin(async move {
                let _ = txn;
                let key = S::from(key);
                Ok(state(self.0.clone().transpose(if key.is_none() {
                    None
                } else {
                    Some(axes(key)?.into_iter().collect())
                })?))
            })
        }))
    }

    fn post<'txn>(self: Box<Self>) -> Option<tc_ir::PostHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_txn, mut params| {
            Box::pin(async move {
                let permutation = optional(&mut params, "perm")
                    .map(axes)
                    .transpose()?
                    .map(|axes| axes.into_iter().collect());

                no_parameters(&params)?;
                Ok(state(self.0.clone().transpose(permutation)?))
            })
        }))
    }
}

get_handler!(AsDense, |S, tensor, txn, key| {
    if !S::from(key).is_none() {
        return Err(TCError::bad_request("as_dense expects no key"));
    }

    Ok(state(tensor.as_dense(txn.id()).await?))
});

get_handler!(Copy, |S, tensor, txn, _key| {
    Ok(state(
        Tensor::copy_from(txn, txn.create_dir().await?, tensor).await?,
    ))
});
