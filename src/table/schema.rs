use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt,
    ops::Bound,
};

use b_table::{ColumnRange, IndexSchema, Range, Schema, validate_index_name};
use b_tree::Schema as BTreeSchema;
use destream::en;
use hr_id::Id;
use safecast::{CastFrom, TryCastFrom};
use tc_error::TCError;
use tc_value::{Value, ValueType};

use crate::btree::StorageConfig;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Column {
    pub name: Id,
    pub dtype: ValueType,
}

impl fmt::Display for Column {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {:?}", self.name, self.dtype)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableIndexSchema {
    column_names: Vec<Id>,
    column_types: Vec<ValueType>,
    storage: StorageConfig,
}

impl TableIndexSchema {
    pub fn new(columns: Vec<Column>, storage: StorageConfig) -> Result<Self, TCError> {
        if columns.is_empty() {
            return Err(tc_error::bad_request!(
                "table index must have at least one column"
            ));
        }

        let column_names = columns.iter().map(|c| c.name.clone()).collect();
        let column_types = columns.iter().map(|c| c.dtype.clone()).collect();

        Ok(Self {
            column_names,
            column_types,
            storage,
        })
    }

    pub fn column_types(&self) -> &[ValueType] {
        &self.column_types
    }

    pub fn storage(&self) -> &StorageConfig {
        &self.storage
    }
}

impl b_tree::Schema for TableIndexSchema {
    type Error = TCError;
    type Value = Value;

    fn block_size(&self) -> usize {
        self.storage.block_size
    }

    fn len(&self) -> usize {
        self.column_names.len()
    }

    fn order(&self) -> usize {
        self.storage.order
    }

    fn validate_prefix(&self, prefix: &[Value]) -> Result<(), Self::Error> {
        if prefix.is_empty() || prefix.len() > self.column_names.len() {
            return Err(tc_error::bad_request!(
                "index separator must contain 1..={} columns",
                self.column_names.len()
            ));
        }

        for (i, (value, expected)) in prefix.iter().zip(self.column_types.iter()).enumerate() {
            let actual = value.class();
            if !expected.accepts(&actual) {
                return Err(tc_error::bad_request!(
                    "column {i} expected {:?} but got {:?}",
                    expected,
                    actual
                ));
            }
        }

        Ok(())
    }

    fn validate_key(&self, key: &[Value]) -> Result<(), Self::Error> {
        if key.len() != self.column_names.len() {
            return Err(tc_error::bad_request!(
                "key arity {} does not match index column count {}",
                key.len(),
                self.column_names.len()
            ));
        }

        self.validate_prefix(key)
    }
}

impl IndexSchema for TableIndexSchema {
    type Id = Id;

    fn columns(&self) -> &[Id] {
        &self.column_names
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableSchema {
    key: Vec<Id>,
    values: Vec<Id>,
    primary: TableIndexSchema,
    indices: Vec<(String, TableIndexSchema)>,
}

impl TableSchema {
    pub fn new(
        key: Vec<Column>,
        values: Vec<Column>,
        indices: Vec<(String, Vec<Id>)>,
        storage: StorageConfig,
    ) -> Result<Self, TCError> {
        let value_columns = validate_schema(&key, &values, &indices)?;
        let key_names: Vec<Id> = key.iter().map(|c| c.name.clone()).collect();
        let value_names: Vec<Id> = values.iter().map(|c| c.name.clone()).collect();

        let mut primary_columns = Vec::with_capacity(key.len() + values.len());
        primary_columns.extend(key.iter().cloned());
        primary_columns.extend(values.iter().cloned());
        let primary = TableIndexSchema::new(primary_columns, storage)?;

        let mut aux_indices = Vec::with_capacity(indices.len());
        for (index_name, column_names) in indices {
            let mut index_columns = Vec::with_capacity(column_names.len() + key.len());
            for name in &column_names {
                index_columns.push(value_columns[name].clone());
            }

            for col in &key {
                index_columns.push(col.clone());
            }

            let index_schema = TableIndexSchema::new(index_columns, storage)?;
            aux_indices.push((index_name, index_schema));
        }

        let schema = Self {
            key: key_names,
            values: value_names,
            primary,
            indices: aux_indices,
        };

        Schema::validate(&schema).map_err(TCError::bad_request)?;
        Ok(schema)
    }

    pub fn key(&self) -> &[Id] {
        &self.key
    }

    pub fn values(&self) -> &[Id] {
        &self.values
    }

    pub fn primary(&self) -> &TableIndexSchema {
        &self.primary
    }

    pub fn indices(&self) -> &[(String, TableIndexSchema)] {
        &self.indices
    }

    pub fn storage(&self) -> &StorageConfig {
        self.primary.storage()
    }

    pub(super) fn same_semantics(&self, other: &Self) -> bool {
        let same_columns = |left: &TableIndexSchema, right: &TableIndexSchema| {
            left.column_names == right.column_names && left.column_types == right.column_types
        };

        self.key == other.key
            && self.values == other.values
            && same_columns(&self.primary, &other.primary)
            && self.indices.len() == other.indices.len()
            && self.indices.iter().zip(&other.indices).all(
                |((name, index), (other_name, other_index))| {
                    name == other_name && same_columns(index, other_index)
                },
            )
    }

    // Resolve column positions once, before streaming the selected rows.
    pub(super) fn validate_updates(
        &self,
        updates: tc_ir::Map<Value>,
    ) -> Result<Vec<(usize, Value)>, TCError> {
        if updates.is_empty() {
            return Err(tc_error::bad_request!(
                "expected at least one updated column"
            ));
        }

        updates
            .into_iter()
            .map(|(name, mut value)| {
                let i = self
                    .values
                    .iter()
                    .position(|column| *column == name)
                    .ok_or_else(|| tc_error::bad_request!("expected a value column, got {name}"))?;

                let dtype = &self.primary.column_types[self.key.len() + i];
                if !crate::decode::normalize_column(dtype, &mut value) {
                    return Err(invalid_column("value", i, dtype, &value));
                }

                Ok((i, value))
            })
            .collect()
    }

    pub(super) fn validate_range(
        &self,
        range: Range<Id, Value>,
    ) -> Result<Range<Id, Value>, TCError> {
        let mut columns = range.into_inner();
        for (name, bound) in &mut columns {
            let i = self
                .columns()
                .position(|column| column == name)
                .ok_or_else(|| tc_error::not_found!("column not found: {name}"))?;

            let dtype = &self.primary.column_types[i];
            let check = |value: &mut Value| {
                if crate::decode::normalize_column(dtype, value) {
                    Ok(())
                } else {
                    Err(invalid_column("bound", i, dtype, value))
                }
            };

            match bound {
                ColumnRange::Eq(value) => check(value)?,
                ColumnRange::In((lower, upper)) => {
                    for end in [lower, upper] {
                        if let Bound::Included(value) | Bound::Excluded(value) = end {
                            check(value)?;
                        }
                    }
                }
            }
        }

        Ok(columns.into())
    }

    pub(super) fn project(&self, columns: Vec<Id>) -> Result<(Self, Vec<usize>), TCError> {
        let projection = columns
            .iter()
            .map(|column| {
                self.columns()
                    .position(|name| name == column)
                    .ok_or_else(|| tc_error::not_found!("column not found: {column}"))
            })
            .collect::<Result<Vec<_>, _>>()?;

        if !columns.starts_with(&self.key) {
            return Err(TCError::bad_request(
                "Table selection must retain the original key prefix",
            ));
        }

        // The projected schema checks uniqueness before the stream moves any fields.
        let mut selected: Vec<Column> = columns
            .into_iter()
            .zip(&projection)
            .map(|(name, &index)| Column {
                name,
                dtype: self.primary.column_types[index].clone(),
            })
            .collect();

        let values = selected.split_off(self.key.len());
        let schema = Self::new(selected, values, Vec::new(), *self.storage())?;
        Ok((schema, projection))
    }
}

impl Schema for TableSchema {
    type Id = Id;
    type Error = TCError;
    type Value = Value;
    type Index = TableIndexSchema;

    fn key(&self) -> &[Id] {
        &self.key
    }

    fn values(&self) -> &[Id] {
        &self.values
    }

    fn primary(&self) -> &TableIndexSchema {
        &self.primary
    }

    fn auxiliary(&self) -> &[(String, TableIndexSchema)] {
        &self.indices
    }

    fn validate_key(&self, mut key: Vec<Value>) -> Result<Vec<Value>, Self::Error> {
        if key.len() != self.key.len() {
            return Err(tc_error::bad_request!(
                "key arity {} does not match schema key arity {}",
                key.len(),
                self.key.len()
            ));
        }

        let key_types = &self.primary.column_types[..self.key.len()];
        validate_column_values(&mut key, key_types, "key")?;
        Ok(key)
    }

    fn validate_values(&self, mut values: Vec<Value>) -> Result<Vec<Value>, Self::Error> {
        if values.len() != self.values.len() {
            return Err(tc_error::bad_request!(
                "value arity {} does not match schema value arity {}",
                values.len(),
                self.values.len()
            ));
        }

        let value_types = &self.primary.column_types[self.key.len()..];
        validate_column_values(&mut values, value_types, "value")?;
        Ok(values)
    }
}

impl TableSchema {
    /// Return an iterator over all column names (key followed by value columns).
    pub fn columns(&self) -> impl Iterator<Item = &Id> {
        self.key.iter().chain(self.values.iter())
    }

    /// Return all column definitions in row order.
    pub fn column_schema(&self) -> impl Iterator<Item = Column> + '_ {
        self.columns()
            .zip(self.primary.column_types())
            .map(|(name, dtype)| Column {
                name: name.clone(),
                dtype: dtype.clone(),
            })
    }

    /// Return the primary-key column definitions.
    pub fn key_schema(&self) -> impl Iterator<Item = Column> + '_ {
        self.column_schema().take(self.key.len())
    }
}

impl TryFrom<Value> for TableSchema {
    type Error = TCError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let (key, values, indices) = parse_schema(Cow::Owned(value))?;
        Self::new(key, values, indices, StorageConfig::default())
    }
}

type Indices = Vec<(String, Vec<Id>)>;

pub(crate) fn row_schema(schema: &Value) -> Result<(usize, Vec<ValueType>), TCError> {
    let (key, values, indices) = parse_schema(Cow::Borrowed(schema))?;
    validate_schema(&key, &values, &indices)?;

    let key_width = key.len();
    let dtypes = key
        .into_iter()
        .chain(values)
        .map(|column| column.dtype)
        .collect();

    Ok((key_width, dtypes))
}

fn parse_schema(schema: Cow<'_, Value>) -> Result<(Vec<Column>, Vec<Column>, Indices), TCError> {
    let (columns, indices) = pair(schema)
        .ok_or_else(|| TCError::bad_request("expected Table schema [[key, values], indices]"))?;

    let (key, values) = pair(columns)
        .ok_or_else(|| TCError::bad_request("expected Table schema columns [key, values]"))?;

    Ok((
        cast_column_list(&key, "key")?,
        cast_column_list(&values, "value")?,
        cast_index_list(indices)?,
    ))
}

fn validate_schema<'a>(
    key: &[Column],
    values: &'a [Column],
    indices: &[(String, Vec<Id>)],
) -> Result<HashMap<&'a Id, &'a Column>, TCError> {
    if key.is_empty() {
        return Err(TCError::bad_request(
            "table schema must have at least one key column",
        ));
    }

    let mut names = HashSet::with_capacity(key.len() + values.len());
    for column in key.iter().chain(values) {
        if !names.insert(&column.name) {
            return Err(tc_error::bad_request!(
                "duplicate Table column {}",
                column.name
            ));
        }
    }

    let value_columns: HashMap<_, _> = values.iter().map(|column| (&column.name, column)).collect();
    let mut names = HashSet::with_capacity(indices.len());
    for (name, columns) in indices {
        validate_index_name(name).map_err(TCError::bad_request)?;
        if !names.insert(name) {
            return Err(tc_error::bad_request!("duplicate Table index name: {name}"));
        }

        let mut unique = HashSet::with_capacity(columns.len());
        if columns.is_empty()
            || columns
                .iter()
                .any(|column| !value_columns.contains_key(column) || !unique.insert(column))
        {
            return Err(tc_error::bad_request!(
                "index {name} must declare unique value columns"
            ));
        }
    }

    Ok(value_columns)
}

pub(crate) fn normalize_row(row: &mut [Value], dtypes: &[ValueType]) -> Result<(), TCError> {
    if row.len() != dtypes.len() {
        return Err(TCError::bad_request(
            "Table row does not match the schema width",
        ));
    }

    validate_column_values(row, dtypes, "row")
}

fn validate_column_values(
    values: &mut [Value],
    dtypes: &[ValueType],
    kind: &str,
) -> Result<(), TCError> {
    for (i, (value, expected)) in values.iter_mut().zip(dtypes).enumerate() {
        if !crate::decode::normalize_column(expected, value) {
            return Err(invalid_column(kind, i, expected, value));
        }
    }

    Ok(())
}

fn invalid_column(kind: &str, i: usize, expected: &ValueType, value: &Value) -> TCError {
    tc_error::bad_request!(
        "{kind} column {i} expected {expected:?} but got {:?}",
        value.class()
    )
}

fn pair(value: Cow<'_, Value>) -> Option<(Cow<'_, Value>, Cow<'_, Value>)> {
    match value {
        Cow::Borrowed(Value::Tuple(fields)) => {
            let [first, second] = fields.as_slice() else {
                return None;
            };

            Some((Cow::Borrowed(first), Cow::Borrowed(second)))
        }
        Cow::Owned(Value::Tuple(fields)) => {
            let [first, second]: [Value; 2] = fields.try_into().ok()?;
            Some((Cow::Owned(first), Cow::Owned(second)))
        }
        _ => None,
    }
}

fn cast_column_list(value: &Value, kind: &str) -> Result<Vec<Column>, TCError> {
    let Value::Tuple(columns) = value else {
        return Err(tc_error::bad_request!("expected Table {kind} column list"));
    };

    columns
        .iter()
        .map(|column| {
            Column::parse(column)
                .ok_or_else(|| tc_error::bad_request!("invalid Table {kind} column"))
        })
        .collect()
}

fn cast_index_list(value: Cow<'_, Value>) -> Result<Indices, TCError> {
    match value {
        Cow::Borrowed(Value::Tuple(indices)) => {
            indices.iter().map(Cow::Borrowed).map(parse_index).collect()
        }
        Cow::Owned(Value::Tuple(indices)) => indices
            .into_iter()
            .map(Cow::Owned)
            .map(parse_index)
            .collect(),
        Cow::Borrowed(Value::None) | Cow::Owned(Value::None) => Ok(Vec::new()),
        _ => Err(TCError::bad_request("expected Table index list")),
    }
}

fn parse_index(index: Cow<'_, Value>) -> Result<(String, Vec<Id>), TCError> {
    let (name, columns) =
        pair(index).ok_or_else(|| TCError::bad_request("expected Table index [name, columns]"))?;

    let name = match name {
        Cow::Borrowed(Value::String(name)) => name.clone(),
        Cow::Owned(Value::String(name)) => name,
        _ => return Err(TCError::bad_request("Table index name must be a string")),
    };

    let columns = match columns.as_ref() {
        Value::Tuple(columns) => columns.as_slice(),
        column => std::slice::from_ref(column),
    };

    let columns = columns
        .iter()
        .map(|column| {
            let Value::String(column) = column else {
                return Err(tc_error::bad_request!(
                    "invalid columns for Table index {name}"
                ));
            };

            column.parse().map_err(TCError::bad_request)
        })
        .collect::<Result<_, _>>()?;

    Ok((name, columns))
}

impl<'en> en::IntoStream<'en> for TableSchema {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        Value::cast_from(self).into_stream(encoder)
    }
}

impl CastFrom<TableSchema> for Value {
    fn cast_from(schema: TableSchema) -> Self {
        let key = schema
            .key
            .iter()
            .zip(schema.primary.column_types().iter().take(schema.key.len()))
            .map(|(name, dtype)| {
                Value::Tuple(vec![
                    Value::String(name.to_string()),
                    Value::cast_from(dtype.clone()),
                ])
            })
            .collect::<Vec<_>>();

        let key = Value::Tuple(key);

        let values = schema
            .values
            .iter()
            .zip(schema.primary.column_types().iter().skip(schema.key.len()))
            .map(|(name, dtype)| {
                Value::Tuple(vec![
                    Value::String(name.to_string()),
                    Value::cast_from(dtype.clone()),
                ])
            })
            .collect::<Vec<_>>();

        let values = Value::Tuple(values);

        let indices = schema
            .indices
            .iter()
            .map(|(name, index_schema)| {
                let col_count = BTreeSchema::len(index_schema) - schema.key.len();
                let cols = index_schema
                    .columns()
                    .iter()
                    .take(col_count)
                    .map(|c| Value::String(c.to_string()))
                    .collect::<Vec<_>>();

                Value::Tuple(vec![Value::String(name.clone()), Value::Tuple(cols)])
            })
            .collect::<Vec<_>>();

        let indices = Value::Tuple(indices);

        Value::Tuple(vec![Value::Tuple(vec![key, values]), indices])
    }
}

impl TryCastFrom<Value> for Column {
    fn can_cast_from(value: &Value) -> bool {
        <(Id, ValueType)>::can_cast_from(value)
    }

    fn opt_cast_from(value: Value) -> Option<Self> {
        Self::parse(&value)
    }
}

impl Column {
    fn parse(value: &Value) -> Option<Self> {
        let Value::Tuple(fields) = value else {
            return None;
        };

        let [
            Value::String(name),
            dtype @ (Value::String(_) | Value::Link(_)),
        ] = fields.as_slice()
        else {
            return None;
        };

        Some(Self {
            name: name.parse().ok()?,
            dtype: ValueType::opt_cast_from(dtype.clone())?,
        })
    }
}

impl CastFrom<Column> for Value {
    fn cast_from(col: Column) -> Self {
        Value::Tuple(vec![
            Value::String(col.name.to_string()),
            Value::cast_from(col.dtype),
        ])
    }
}

impl fmt::Display for TableSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TableSchema(key={:?}, values={:?}",
            self.key, self.values
        )?;

        if !self.indices.is_empty() {
            write!(
                f,
                ", indices={:?}",
                self.indices.iter().map(|(n, _)| n).collect::<Vec<_>>()
            )?;
        }

        write!(f, ")")
    }
}
