//! Shared version visibility and lifecycle ordering; concrete collections own storage and reservations.

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::io;
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use collate::{Collate, OverlapsRange};
use tc_error::TCResult;
use tc_ir::{Id, TxnId};
use txn_lock::semaphore::{PermitRead, PermitWrite, Semaphore};

pub(crate) mod storage;

pub(crate) trait NativeDelta {
    type File: crate::CollectionFile;

    fn allocation(&self) -> &Arc<storage::Allocation<Self::File>>;

    fn units(&self) -> impl Future<Output = io::Result<u64>> + Send;
}

#[derive(Clone, Debug)]
struct Version {
    /// The transaction in a receipt, or the last transaction covered by a run.
    through: TxnId,
    id: Id,
    units: u64,
}

impl Version {
    fn check_units(&self, units: u64) -> TCResult<()> {
        if units == self.units {
            Ok(())
        } else {
            Err(freqfs::IntegrityError::invalid_data("native version size mismatch").into())
        }
    }
}

struct State<D> {
    // None records a committed decision without allocating an empty delta. Its
    // presence still prevents late writes and makes repeated commit idempotent.
    committed: BTreeMap<TxnId, Option<Arc<D>>>,
    pending: BTreeMap<TxnId, Arc<D>>,
    finalized: Option<TxnId>,
    compacted: Vec<(Version, Arc<D>)>,
    replaying: Option<TxnId>,
    failed: bool,
}

impl<D> State<D> {
    fn check_readable(&self, txn_id: TxnId) -> TCResult<()> {
        if self.failed {
            return Err(freqfs::IntegrityError::invalid_data(
                "collection publication interrupted; reopen storage",
            )
            .into());
        }

        if self.finalized.is_some_and(|cutoff| txn_id <= cutoff) {
            return Err(txn_lock::Error::Outdated.into());
        }

        Ok(())
    }

    fn check_writable(&self, txn_id: TxnId) -> TCResult<()> {
        self.check_readable(txn_id)?;
        if self.committed.contains_key(&txn_id) {
            return Err(txn_lock::Error::Committed.into());
        }

        Ok(())
    }

    fn check_ordered_write(&self, id: TxnId) -> TCResult<()> {
        self.check_writable(id)?;
        if self.replaying != Some(id)
            && self
                .committed
                .range((Excluded(id), Unbounded))
                .any(|(_, delta)| delta.is_some())
        {
            return Err(txn_lock::Error::Conflict.into());
        }

        Ok(())
    }
}

/// Shared mutable versions, with no storage handles or reservation policy.
pub(crate) struct Versions<D> {
    state: Arc<RwLock<State<D>>>,
}

// A cancelled durable operation may have already published its descriptor.
// Mark the live owner failed unless the entire transition completes.
struct Publication<'a, D> {
    versions: &'a Versions<D>,
    complete: bool,
}

impl<D> Drop for Publication<'_, D> {
    fn drop(&mut self) {
        if !self.complete {
            self.versions.write_state().failed = true;
        }
    }
}

struct ReplayScope<'a, D>(&'a Versions<D>);

impl<D> Drop for ReplayScope<'_, D> {
    fn drop(&mut self) {
        self.0.write_state().replaying = None;
    }
}

impl<D> Clone for Versions<D> {
    fn clone(&self) -> Self {
        Self {
            state: self.state.clone(),
        }
    }
}

impl<D> Versions<D> {
    pub async fn load<F, Load, Loaded>(store: &storage::Store<F>, mut load: Load) -> TCResult<Self>
    where
        F: crate::CollectionFile,
        Load: FnMut(Arc<storage::Allocation<F>>) -> Loaded,
        Loaded: Future<Output = TCResult<(Arc<D>, u64)>>,
    {
        let (finalized, runs) = store.frontier().await?;
        let mut ids = std::collections::BTreeSet::new();
        let mut check_id = |version: &Version| -> TCResult<()> {
            if ids.insert(version.id.clone()) {
                Ok(())
            } else {
                Err(freqfs::IntegrityError::invalid_data("duplicate native version").into())
            }
        };

        let mut compacted = Vec::with_capacity(runs.len());
        for run in runs {
            check_id(&run)?;
            let (delta, units) = load(store.open(&run).await?).await?;
            run.check_units(units)?;
            compacted.push((run, delta));
        }

        let mut committed = BTreeMap::new();
        for version in store.receipts(finalized).await? {
            check_id(&version)?;
            let (delta, units) = load(store.open(&version).await?).await?;
            version.check_units(units)?;
            committed.insert(version.through, Some(delta));
        }

        let versions = Self {
            state: Arc::new(RwLock::new(State {
                committed,
                pending: BTreeMap::new(),
                finalized,
                compacted,
                replaying: None,
                failed: false,
            })),
        };

        store.reclaim().await?;
        Ok(versions)
    }

    pub async fn recover<F, C, R, Replay, Replayed>(
        &self,
        store: &storage::Store<F>,
        semaphore: &Semaphore<TxnId, C, R>,
        id: TxnId,
        replay: Replay,
    ) -> TCResult<()>
    where
        F: crate::CollectionFile,
        D: NativeDelta<File = F>,
        Replay: FnOnce() -> Replayed,
        Replayed: Future<Output = TCResult<()>>,
    {
        {
            let mut state = self.write_state();
            if state.failed {
                return Err(freqfs::IntegrityError::invalid_data(
                    "collection publication interrupted",
                )
                .into());
            }

            if state.finalized.is_some_and(|cutoff| id <= cutoff)
                || state.committed.contains_key(&id)
            {
                return Ok(());
            }

            if state.replaying.is_some() {
                return Err(txn_lock::Error::Conflict.into());
            }

            state.replaying = Some(id);
        }

        {
            // An accepted older transaction can still need replay after a newer
            // disjoint mutation published its native receipt.
            let _replay = ReplayScope(self);
            replay().await?;
        }

        self.commit_durable(store, semaphore, id).await
    }

    pub async fn commit_durable<F, C, R>(
        &self,
        store: &storage::Store<F>,
        semaphore: &Semaphore<TxnId, C, R>,
        id: TxnId,
    ) -> TCResult<()>
    where
        F: crate::CollectionFile,
        D: NativeDelta<File = F>,
    {
        let (committed, delta) = {
            let state = self.read_state();
            state.check_readable(id)?;
            (
                state.committed.contains_key(&id),
                state.pending.get(&id).cloned(),
            )
        };

        if committed {
            return Ok(semaphore.finalize(&id, false)?);
        }

        let mut publication = Publication {
            versions: self,
            complete: false,
        };

        if let Some(delta) = delta {
            let units = delta.units().await?;
            store.write_receipt(id, delta.allocation(), units).await?;
        }

        {
            // Callers have sealed mutations. The receipt is durable before the
            // delta becomes visible, and retained snapshots keep their handles.
            let mut state = self.write_state();
            state.check_readable(id)?;
            if !state.committed.contains_key(&id) {
                let delta = state.pending.remove(&id);
                state.committed.insert(id, delta);
            }
        }

        semaphore.finalize(&id, false)?;
        publication.complete = true;
        Ok(())
    }

    pub async fn rollback_durable<F, C, R>(
        &self,
        store: &storage::Store<F>,
        semaphore: &Semaphore<TxnId, C, R>,
        id: &TxnId,
    ) -> TCResult<()>
    where
        F: crate::CollectionFile,
        D: NativeDelta<File = F>,
    {
        let discarded = {
            let mut state = self.write_state();
            state.check_readable(*id)?;
            if state.committed.contains_key(id) {
                return Err(txn_lock::Error::Conflict.into());
            }

            state.pending.remove(id)
        };

        semaphore.finalize(id, false)?;
        if let Some(delta) = discarded {
            let allocation = delta.allocation().id().clone();
            drop(delta);
            store.discard(&allocation).await?;
        }

        Ok(())
    }

    pub async fn finalize_durable<F, C, R, Merge, Merged>(
        &self,
        store: &storage::Store<F>,
        semaphore: &Semaphore<TxnId, C, R>,
        cutoff: TxnId,
        mut merge: Merge,
    ) -> TCResult<()>
    where
        F: crate::CollectionFile,
        D: NativeDelta<File = F>,
        Merge: FnMut(Arc<D>, Arc<D>, bool) -> Merged,
        Merged: Future<Output = TCResult<(Arc<D>, Option<u64>)>>,
    {
        let (mut runs, committed) = {
            let state = self.read_state();
            if state.failed {
                return Err(freqfs::IntegrityError::invalid_data(
                    "collection publication interrupted",
                )
                .into());
            }

            if state.finalized.is_some_and(|id| cutoff <= id) {
                return Ok(());
            }

            (
                state.compacted.clone(),
                state
                    .committed
                    .range(..=cutoff)
                    .filter_map(|(id, delta)| delta.as_ref().map(|delta| (*id, delta.clone())))
                    .collect::<Vec<_>>(),
            )
        };

        let mut publication = Publication {
            versions: self,
            complete: false,
        };

        // Only unpublished outputs are disposable before the descriptor switch.
        // Decreasing size classes keep at most u64::BITS output leases here.
        let mut temporary = BTreeMap::new();
        for (id, delta) in committed {
            let version = store.receipt(id).await?;
            if version.units == 0 {
                continue;
            }

            runs.push((version, delta));

            while runs.len() >= 2 {
                let newer = &runs[runs.len() - 1].0;
                let older = &runs[runs.len() - 2].0;
                if older.units.ilog2() > newer.units.ilog2() {
                    break;
                }

                let (newer, right) = runs.pop().expect("newer run");
                let (older, left) = runs.pop().expect("older run");
                let (output, fresh) = merge(left, right, runs.is_empty()).await?;

                if temporary.remove(&older.id).is_some() {
                    store.discard(&older.id).await?;
                }

                // Without a fresh allocation, the callback returns the newer run's delta.
                let Some(units) = fresh else {
                    runs.push((newer, output));
                    continue;
                };

                let allocation = output.allocation();
                if temporary.remove(&newer.id).is_some() {
                    store.discard(&newer.id).await?;
                }

                if units != 0 {
                    temporary.insert(allocation.id().clone(), allocation.clone());
                    runs.push((
                        Version {
                            through: newer.through,
                            id: allocation.id().clone(),
                            units,
                        },
                        output,
                    ));
                } else {
                    let id = allocation.id().clone();
                    drop(output);
                    store.discard(&id).await?;
                }
            }
        }
        // Intermediate merges are reconstructible from the old published inputs.
        // Synchronize each surviving output once, before publishing its descriptor.
        for allocation in temporary.values() {
            allocation.dir().sync_all().await?;
        }

        drop(temporary);
        store
            .publish(
                Some(cutoff),
                runs.iter().map(|(run, _)| run.clone()).collect(),
            )
            .await?;

        let discarded = {
            let mut state = self.write_state();
            let mut committed = state.committed.split_off(&cutoff);
            let at_cutoff = committed.remove(&cutoff);
            let mut pending = state.pending.split_off(&cutoff);
            let pending_cutoff = pending.remove(&cutoff);
            let discarded = (
                std::mem::replace(&mut state.compacted, runs),
                std::mem::replace(&mut state.committed, committed),
                at_cutoff,
                std::mem::replace(&mut state.pending, pending),
                pending_cutoff,
            );

            state.finalized = Some(cutoff);
            discarded
        };

        // Native handles release outside the bookkeeping guard, before reclamation.
        drop(discarded);
        semaphore.finalize(&cutoff, true)?;
        store.reclaim().await?;
        publication.complete = true;
        Ok(())
    }

    pub fn new() -> Self {
        Self {
            state: Arc::new(RwLock::new(State {
                committed: BTreeMap::new(),
                pending: BTreeMap::new(),
                finalized: None,
                compacted: Vec::new(),
                replaying: None,
                failed: false,
            })),
        }
    }

    fn read_state(&self) -> RwLockReadGuard<'_, State<D>> {
        self.state.read().expect("collection state poisoned")
    }

    fn write_state(&self) -> RwLockWriteGuard<'_, State<D>> {
        self.state.write().expect("collection state poisoned")
    }

    pub(crate) fn check_readable(&self, id: TxnId) -> TCResult<()> {
        self.read_state().check_readable(id)
    }

    pub(crate) fn check_writable(&self, id: TxnId) -> TCResult<()> {
        self.read_state().check_writable(id)
    }

    /// Acquire a read permit and select visible versions. Validate eligibility
    /// before waiting and again when selecting versions.
    pub(crate) async fn read_snapshot<C, R>(
        &self,
        semaphore: &Semaphore<TxnId, C, R>,
        id: TxnId,
        range: R,
    ) -> TCResult<(PermitRead<R>, Vec<Arc<D>>)>
    where
        C: Collate + Clone + Send + Sync,
        R: OverlapsRange<R, C> + fmt::Debug + Send + Sync,
    {
        self.check_readable(id)?;
        let permit = semaphore.read(id, range).await?;
        Ok((permit, self.visible_versions(id)?))
    }

    /// Acquire a read snapshot without waiting for the permit.
    pub(crate) fn try_read_snapshot<C, R>(
        &self,
        semaphore: &Semaphore<TxnId, C, R>,
        id: TxnId,
        range: R,
    ) -> TCResult<(PermitRead<R>, Vec<Arc<D>>)>
    where
        C: Collate + Clone + Send + Sync,
        R: OverlapsRange<R, C> + fmt::Debug + Send + Sync,
    {
        self.check_readable(id)?;
        let permit = semaphore.try_read(id, range)?;
        Ok((permit, self.visible_versions(id)?))
    }

    /// Reserve a mutation under the same bookkeeping lock used by publication.
    pub(crate) fn try_write<C, R>(
        &self,
        semaphore: &Semaphore<TxnId, C, R>,
        id: TxnId,
        range: R,
    ) -> TCResult<PermitWrite<R>>
    where
        C: Collate + Clone + Send + Sync,
        R: OverlapsRange<R, C> + fmt::Debug + Send + Sync,
    {
        let state = self.read_state();
        state.check_ordered_write(id)?;
        Ok(semaphore.try_write(id, range)?)
    }

    /// Check ordered admission before preparing an unpublished assignment.
    /// Inspect the pending version under the same bookkeeping lock.
    pub(crate) fn inspect_pending_write<R>(
        &self,
        id: TxnId,
        inspect: impl FnOnce(Option<&D>) -> R,
    ) -> TCResult<R> {
        let state = self.read_state();
        state.check_ordered_write(id)?;
        Ok(inspect(state.pending.get(&id).map(Arc::as_ref)))
    }

    /// Publish a complete replacement once construction and source reads finish.
    /// Validate the previous pending version under the publication lock.
    pub(crate) fn replace_pending(
        &self,
        id: TxnId,
        delta: Arc<D>,
        validate: impl FnOnce(Option<&D>) -> TCResult<()>,
    ) -> TCResult<()> {
        let replaced = {
            let mut state = self.write_state();
            state.check_writable(id)?;
            validate(state.pending.get(&id).map(Arc::as_ref))?;
            state.pending.insert(id, delta)
        };

        drop(replaced);
        Ok(())
    }

    /// Adopt an unpublished patch or merge it under the caller's reservation.
    /// Validation and selection share a lock. Native I/O runs after unlocking.
    pub(crate) async fn merge_pending<Fut>(
        &self,
        id: TxnId,
        patch: Arc<D>,
        validate: impl FnOnce(Option<&D>) -> TCResult<()>,
        merge: impl FnOnce(Arc<D>, Arc<D>) -> Fut,
    ) -> TCResult<()>
    where
        Fut: Future<Output = TCResult<()>>,
    {
        let pending = {
            use std::collections::btree_map::Entry;

            let mut state = self.write_state();
            state.check_writable(id)?;
            match state.pending.entry(id) {
                Entry::Vacant(entry) => {
                    validate(None)?;
                    entry.insert(patch);
                    return Ok(());
                }
                Entry::Occupied(entry) => {
                    validate(Some(entry.get()))?;
                    entry.get().clone()
                }
            }
        };

        merge(pending, patch).await
    }

    /// Select committed versions and this transaction's pending delta. The caller
    /// holds the reservation for any data it reads through these handles.
    pub fn visible_versions(&self, txn_id: TxnId) -> TCResult<Vec<Arc<D>>> {
        let state = self.read_state();
        state.check_readable(txn_id)?;

        // Append this transaction's pending delta last for newest-first precedence.
        Ok(Self::committed_deltas(&state, txn_id)
            .chain(state.pending.get(&txn_id))
            .cloned()
            .collect())
    }

    /// Select the committed baseline for replacement under the caller's write permit.
    pub fn committed_versions(&self, txn_id: TxnId) -> TCResult<Vec<Arc<D>>> {
        let state = self.read_state();
        state.check_readable(txn_id)?;
        Ok(Self::committed_deltas(&state, txn_id).cloned().collect())
    }

    fn committed_deltas(state: &State<D>, txn_id: TxnId) -> impl Iterator<Item = &Arc<D>> {
        state.compacted.iter().map(|(_, delta)| delta).chain(
            state
                .committed
                .range(..=txn_id)
                .filter_map(|(_, delta)| delta.as_ref()),
        )
    }

    /// Find the newest delta which determines a point result. An explicit
    /// deletion is a result, so callers can distinguish it from falling through
    /// to the immutable base. The caller holds the key's reservation.
    pub async fn lookup<R, F, Fut>(
        &self,
        txn_id: TxnId,
        mut include_pending: bool,
        mut lookup: F,
    ) -> TCResult<Option<R>>
    where
        F: FnMut(Arc<D>) -> Fut,
        Fut: Future<Output = io::Result<Option<R>>>,
    {
        let mut before = Included(txn_id);
        let mut frontier = None;
        loop {
            let next = {
                let state = self.read_state();
                state.check_readable(txn_id)?;

                // Compaction can replace layers while the lookup awaits I/O.
                // Restart selection against the new frontier after a miss.
                if frontier != state.finalized {
                    before = Included(txn_id);
                    frontier = state.finalized;
                }

                let pending = if std::mem::take(&mut include_pending) {
                    state.pending.get(&txn_id).map(|delta| (txn_id, delta))
                } else {
                    None
                };

                pending
                    .or_else(|| {
                        state
                            .committed
                            .range((Unbounded, before))
                            .rev()
                            .find_map(|(id, delta)| delta.as_ref().map(|delta| (*id, delta)))
                    })
                    .or_else(|| {
                        state
                            .compacted
                            .iter()
                            .rev()
                            .find(|(run, _)| match before {
                                Excluded(id) => run.through < id,
                                Included(id) => run.through <= id,
                                Unbounded => true,
                            })
                            .map(|(run, delta)| (run.through, delta))
                    })
                    .map(|(id, delta)| (id, delta.clone()))
            };

            let Some((id, delta)) = next else {
                return Ok(None);
            };

            before = Excluded(id);
            tokio::task::coop::consume_budget().await;
            if let Some(result) = lookup(delta).await? {
                return Ok(Some(result));
            }
        }
    }

    /// Prepare without a bookkeeping guard, then recheck before publication.
    pub async fn pending<F: Future<Output = TCResult<Arc<D>>>>(
        &self,
        txn_id: TxnId,
        create: impl FnOnce() -> F,
    ) -> TCResult<Arc<D>> {
        {
            let state = self.read_state();
            state.check_writable(txn_id)?;
            if let Some(delta) = state.pending.get(&txn_id) {
                return Ok(delta.clone());
            }
        }

        let delta = create().await?;
        // Concurrent disjoint writes may have prepared another allocation. Keep
        // the published one, and never publish after a lifecycle decision.
        let pending = {
            let mut state = self.write_state();
            state.check_writable(txn_id)?;
            match state.pending.entry(txn_id) {
                std::collections::btree_map::Entry::Vacant(entry) => entry.insert(delta).clone(),
                std::collections::btree_map::Entry::Occupied(entry) => entry.get().clone(),
            }
        };

        // A losing construction is released after the bookkeeping guard.
        Ok(pending)
    }
}

#[cfg(test)]
#[path = "../tests/unit/persistence/tests.rs"]
mod tests;
