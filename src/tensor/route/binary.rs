//! Binary Tensor handlers accept either a scalar or a Tensor as their right operand.

use super::super::Tensor;
use super::{no_parameters, parameter, state};
use crate::{CollectionState, StorageContext};

macro_rules! binary_handler {
    ($($handler:ident => $method:ident, $scalar:ident);* $(;)?) => {
        $(struct $handler<'a, Txn: StorageContext>(&'a Tensor<Txn>);

        impl<'a, S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, S>
            for $handler<'a, Txn>
        {
            fn post<'txn>(self: Box<Self>) -> Option<tc_ir::PostHandler<'a, 'txn, S>>
            where
                'txn: 'a,
            {
                Some(Box::new(move |txn, mut params| {
                    Box::pin(async move {
                        let right = parameter(&mut params, "r")?;
                        if let Some(scalar) = right.as_number() {
                            no_parameters(&params)?;
                            return Ok(state(self.0.$scalar(txn.id(), scalar).await?));
                        }

                        let right = right.into_tensor()?;
                        no_parameters(&params)?;
                        Ok(state(self.0.$method(txn.id(), &right).await?))
                    })
                }))
            }
        })*
    };
}

pub(super) use binary_handler;

pub(super) struct Cond<'a, Txn: StorageContext>(pub(super) &'a Tensor<Txn>);

impl<'a, S: CollectionState<Txn = Txn>, Txn: StorageContext> tc_ir::Handler<'a, S>
    for Cond<'a, Txn>
{
    fn post<'txn>(self: Box<Self>) -> Option<tc_ir::PostHandler<'a, 'txn, S>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, mut params| {
            Box::pin(async move {
                let then = parameter(&mut params, "then")?.into_tensor()?;
                let or_else = parameter(&mut params, "or_else")?.into_tensor()?;
                no_parameters(&params)?;
                Ok(state(self.0.cond(txn.id(), &then, &or_else).await?))
            })
        }))
    }
}
