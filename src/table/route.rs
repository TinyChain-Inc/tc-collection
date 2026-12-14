//! Table-owned routes for persistent tables and read-only views.

use b_table::Range;
use number_general::{Number, NumberClass, UIntType};
use safecast::{CastFrom, Match, TryCastInto};
use tc_error::{TCResult, bad_request};
use tc_ir::{Id, Map, Scalar};
use tc_value::Value;

use super::Table;
use crate::{CollectionState, StorageContext};
use selector::{KeyOrRange, cast_into_range};

mod selector;

struct TableHandler<'a, Txn: StorageContext>(&'a Table<Txn>);
struct ContainsHandler<'a, Txn: StorageContext>(&'a Table<Txn>);
struct CountHandler<'a, Txn: StorageContext>(&'a Table<Txn>);
struct InsertHandler<'a, Txn: StorageContext>(&'a Table<Txn>);
struct IsEmptyHandler<'a, Txn: StorageContext>(&'a Table<Txn>);
struct LimitHandler<'a, Txn: StorageContext>(&'a Table<Txn>);
struct OrderHandler<'a, Txn: StorageContext>(&'a Table<Txn>);
struct SelectHandler<'a, Txn: StorageContext>(&'a Table<Txn>);

struct SchemaHandler<'a, Txn: StorageContext> {
    table: &'a Table<Txn>,
    schema_fn: fn(&Table<Txn>) -> Value,
}

impl<'a, Txn: StorageContext> SchemaHandler<'a, Txn> {
    fn new(table: &'a Table<Txn>, schema_fn: fn(&Table<Txn>) -> Value) -> Self {
        Self { table, schema_fn }
    }
}

/// Return all column definitions.
fn column_schema<Txn: StorageContext>(table: &Table<Txn>) -> Value {
    let columns = table
        .schema()
        .column_schema()
        .map(Value::cast_from)
        .collect();

    Value::Tuple(columns)
}

/// Return the primary-key column definitions.
fn key_columns<Txn: StorageContext>(table: &Table<Txn>) -> Value {
    let key = table.schema().key_schema().map(Value::cast_from).collect();
    Value::Tuple(key)
}

/// Return the primary-key column names.
fn key_names<Txn: StorageContext>(table: &Table<Txn>) -> Value {
    Value::Tuple(
        table
            .schema()
            .key()
            .iter()
            .map(|name| Value::String(name.to_string()))
            .collect(),
    )
}

impl<State, Txn> tc_ir::Route<State> for Table<Txn>
where
    State: crate::CollectionState<Txn = Txn>,
    Txn: StorageContext,
{
    fn route<'a>(
        &'a self,
        path: &[pathlink::PathSegment],
    ) -> Option<Box<dyn tc_ir::Handler<'a, State> + 'a>> {
        let handler: Box<dyn tc_ir::Handler<'a, State> + 'a> = if path.is_empty() {
            Box::new(TableHandler(self))
        } else if path.len() == 1 {
            match path[0].as_str() {
                "columns" => Box::new(SchemaHandler::new(self, column_schema)),
                "contains" => Box::new(ContainsHandler(self)),
                "count" => Box::new(CountHandler(self)),
                "insert" => Box::new(InsertHandler(self)),
                "is_empty" => Box::new(IsEmptyHandler(self)),
                "key_columns" => Box::new(SchemaHandler::new(self, key_columns)),
                "key_names" => Box::new(SchemaHandler::new(self, key_names)),
                "limit" => Box::new(LimitHandler(self)),
                "order" => Box::new(OrderHandler(self)),
                "select" => Box::new(SelectHandler(self)),
                _ => return None,
            }
        } else {
            return None;
        };

        Some(handler)
    }
}

fn update_values(value: Scalar) -> TCResult<Map<Value>> {
    let Scalar::Map(values) = value else {
        return Err(bad_request!("invalid update values: expected a map"));
    };

    values
        .into_iter()
        .map(|(name, value)| {
            value
                .try_cast_into(|value| bad_request!("invalid update value for {name}: {value:?}"))
                .map(|value| (name, value))
        })
        .collect()
}

fn value_from_state<State: CollectionState>(state: State, expected: &str) -> TCResult<Value> {
    state
        .into_scalar()?
        .try_cast_into(|state| bad_request!("expected {expected}, not {state:?}"))
}

impl<'a, State, Txn> tc_ir::Handler<'a, State> for TableHandler<'a, Txn>
where
    State: CollectionState<Txn = Txn>,
    Txn: StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, request| {
            Box::pin(async move {
                let txn_id = txn.id();
                let table = self.0;
                let value: Value =
                    request.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                match KeyOrRange::try_from_value(table.schema(), value)? {
                    KeyOrRange::All => Ok(State::from(table.read_view())),
                    KeyOrRange::Range(range) => {
                        let slice = table.slice(range, &[], false)?;
                        Ok(State::from(slice))
                    }
                    KeyOrRange::Key(key) => match table.read_row(txn_id, &key).await? {
                        Some(row) => Ok(State::from(Value::Tuple(row.into_vec()))),
                        None => Ok(State::from(Value::None)),
                    },
                }
            })
        }))
    }

    fn put<'txn>(self: Box<Self>) -> Option<tc_ir::PutHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key, value| {
            Box::pin(async move {
                let table = self.0;
                let key: Value =
                    key.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                let value = value.into_scalar()?;
                match KeyOrRange::try_from_value(table.schema(), key)? {
                    KeyOrRange::All => {
                        table
                            .update(txn, Range::default(), update_values(value)?)
                            .await
                    }
                    KeyOrRange::Range(range) => {
                        table.update(txn, range, update_values(value)?).await
                    }
                    KeyOrRange::Key(key) => {
                        let value: Value =
                            value.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                        let values = match value {
                            Value::Tuple(values) => values,
                            value => vec![value],
                        };

                        table.upsert_row(txn, key, values).await
                    }
                }
            })
        }))
    }

    fn post<'txn>(self: Box<Self>) -> Option<tc_ir::PostHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_txn, request| {
            Box::pin(async move {
                let table = self.0;
                let value = Value::Tuple(
                    request
                        .into_iter()
                        .map(|(id, state)| {
                            value_from_state(state, "a Table bound").map(|value| {
                                Value::Tuple(vec![Value::String(id.to_string()), value])
                            })
                        })
                        .collect::<TCResult<_>>()?,
                );

                let range = cast_into_range(table.schema(), value)?;
                let slice = table.slice(range, &[], false)?;
                Ok(State::from(slice))
            })
        }))
    }

    fn delete<'txn>(self: Box<Self>) -> Option<tc_ir::DeleteHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, request| {
            Box::pin(async move {
                let table = self.0;
                let value: Value =
                    request.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                match KeyOrRange::try_from_value(table.schema(), value)? {
                    KeyOrRange::All => table.truncate(txn, Range::default()).await,
                    KeyOrRange::Key(key) => table.delete_row(txn, key).await,
                    KeyOrRange::Range(range) => table.truncate(txn, range).await,
                }
            })
        }))
    }
}

impl<'a, State, Txn> tc_ir::Handler<'a, State> for ContainsHandler<'a, Txn>
where
    State: CollectionState<Txn = Txn>,
    Txn: StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, request| {
            Box::pin(async move {
                let txn_id = txn.id();
                let table = self.0;
                let value: Value =
                    request.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                let filled = match KeyOrRange::try_from_value(table.schema(), value)? {
                    KeyOrRange::All => !table.is_empty(txn_id).await?,
                    KeyOrRange::Key(key) => table.contains_row(txn_id, &key).await?,
                    KeyOrRange::Range(range) => {
                        let slice = table.slice(range, &[], false)?;
                        !slice.is_empty(txn_id).await?
                    }
                };

                Ok(State::from(Value::from(filled)))
            })
        }))
    }
}

impl<'a, State, Txn> tc_ir::Handler<'a, State> for CountHandler<'a, Txn>
where
    State: CollectionState<Txn = Txn>,
    Txn: StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, request| {
            Box::pin(async move {
                let txn_id = txn.id();
                let table = self.0;
                let value: Value =
                    request.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                let count: u64 = match KeyOrRange::try_from_value(table.schema(), value)? {
                    KeyOrRange::All => table.count(txn_id).await?,
                    KeyOrRange::Key(key) => u64::from(table.contains_row(txn_id, &key).await?),
                    KeyOrRange::Range(range) => {
                        let slice = table.slice(range, &[], false)?;
                        slice.count(txn_id).await?
                    }
                };

                Ok(State::from(count))
            })
        }))
    }
}

impl<'a, State, Txn> tc_ir::Handler<'a, State> for IsEmptyHandler<'a, Txn>
where
    State: CollectionState<Txn = Txn>,
    Txn: StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, request| {
            Box::pin(async move {
                let txn_id = txn.id();
                let table = self.0;
                let value: Value =
                    request.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                let empty = match KeyOrRange::try_from_value(table.schema(), value)? {
                    KeyOrRange::All => table.is_empty(txn_id).await?,
                    KeyOrRange::Key(key) => !table.contains_row(txn_id, &key).await?,
                    KeyOrRange::Range(range) => {
                        table.slice(range, &[], false)?.is_empty(txn_id).await?
                    }
                };

                Ok(State::from(Value::from(empty)))
            })
        }))
    }
}

impl<'a, State, Txn> tc_ir::Handler<'a, State> for InsertHandler<'a, Txn>
where
    State: CollectionState<Txn = Txn>,
    Txn: StorageContext,
{
    fn put<'txn>(self: Box<Self>) -> Option<tc_ir::PutHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |txn, key, values| {
            Box::pin(async move {
                let table = self.0;
                let key = value_from_state(State::from(key), "a Table key")?;
                let key: Vec<Value> =
                    key.try_cast_into(|value| bad_request!("expected a Table key, not {value:?}"))?;

                let values = value_from_state(values, "Table values")?;
                let values: Vec<Value> = values
                    .try_cast_into(|value| bad_request!("expected Table values, not {value:?}"))?;

                table.insert_row(txn, key, values).await
            })
        }))
    }
}

impl<'a, State, Txn> tc_ir::Handler<'a, State> for LimitHandler<'a, Txn>
where
    State: CollectionState<Txn = Txn>,
    Txn: StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_txn, request| {
            Box::pin(async move {
                let table = self.0;
                let value: Value =
                    request.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                let Value::Number(limit @ (Number::UInt(_) | Number::Int(_) | Number::Float(_))) =
                    value
                else {
                    return Err(bad_request!("limit must be a nonnegative integer"));
                };

                let limit = UIntType::U64.try_cast(limit).map_err(|error| {
                    bad_request!("limit must be a nonnegative integer").consume(error)
                })?;

                Ok(State::from(table.limit(u64::from(limit))))
            })
        }))
    }
}

impl<'a, State, Txn> tc_ir::Handler<'a, State> for OrderHandler<'a, Txn>
where
    State: CollectionState<Txn = Txn>,
    Txn: StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_txn, request| {
            Box::pin(async move {
                let table = self.0;
                let value: Value =
                    request.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                let (columns, reverse): (Vec<Id>, bool) = if value.matches::<(Vec<Id>, bool)>() {
                    value.try_cast_into(|v| bad_request!("invalid order request: {v:?}"))?
                } else {
                    let columns =
                        value.try_cast_into(|v| bad_request!("invalid column list: {v:?}"))?;

                    (columns, false)
                };

                Ok(State::from(table.order_by(&columns, reverse)?))
            })
        }))
    }
}

impl<'a, State, Txn> tc_ir::Handler<'a, State> for SelectHandler<'a, Txn>
where
    State: CollectionState<Txn = Txn>,
    Txn: StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_txn, request| {
            Box::pin(async move {
                let table = self.0;
                let value: Value =
                    request.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                let columns: Vec<Id> =
                    value.try_cast_into(|v| bad_request!("invalid column list: {v:?}"))?;

                Ok(State::from(table.select(&columns)?))
            })
        }))
    }
}

impl<'a, State, Txn> tc_ir::Handler<'a, State> for SchemaHandler<'a, Txn>
where
    State: CollectionState<Txn = Txn>,
    Txn: StorageContext,
{
    fn get<'txn>(self: Box<Self>) -> Option<tc_ir::GetHandler<'a, 'txn, State>>
    where
        'txn: 'a,
    {
        Some(Box::new(move |_txn, request| {
            Box::pin(async move {
                let value: Value =
                    request.try_cast_into(|s| bad_request!("expected a value, not {s:?}"))?;

                if value != Value::None {
                    return Err(bad_request!("this route takes no parameters"));
                }

                Ok(State::from((self.schema_fn)(self.table)))
            })
        }))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/table/public/tests.rs"]
mod tests;
