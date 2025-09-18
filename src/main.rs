// Implementing B+ tree data structure in Rust from scratch.

use std::cell::RefCell;
use std::rc::Rc;

/// Fan-out: max children per internal node. Real DBs use large values (hundreds),
/// but we keep it small for clarity and testing.
/// Max keys per node = ORDER - 1.
const ORDER: usize = 4;
const MAX_KEYS: usize = ORDER - 1;

#[derive(Clone, Debug)]
struct KV<K, V> {
    key: K,
    value: V,
}

/// Node enum: either Internal or Leaf.
/// Generics constrained by Ord + Clone so we can compare and clone keys for splits.
#[derive(Debug)]
enum Node<K: Ord + Clone, V: Clone> {
    Internal(InternalNode<K, V>),
    Leaf(LeafNode<K, V>),
}

/// Internal nodes store separator keys and child pointers (no values).
#[derive(Debug)]
struct InternalNode<K: Ord + Clone, V: Clone> {
    keys: Vec<K>,                                 // separator keys, length = n
    children: Vec<Rc<RefCell<Node<K, V>>>>,       // child pointers, length = n + 1
}

/// Leaf nodes store actual key-value pairs and a link to the next leaf for range scans.
#[derive(Debug)]
struct LeafNode<K: Ord + Clone, V: Clone> {
    entries: Vec<KV<K, V>>,                       // sorted key-value pairs
    next: Option<Rc<RefCell<Node<K, V>>>>,        // pointer to next leaf (linked list)
}

/// The B+ tree root container.
#[derive(Debug)]
pub struct BPlusTree<K: Ord + Clone, V: Clone> {
    root: Rc<RefCell<Node<K, V>>>,
}

impl<K: Ord + Clone, V: Clone> BPlusTree<K, V> {
    /// Start with a single empty leaf as root.
    pub fn new() -> Self {
        let leaf = LeafNode {
            entries: Vec::new(),
            next: None,
        };
        Self {
            root: Rc::new(RefCell::new(Node::Leaf(leaf))),
        }
    }

    // -------------------------
    // Public API
    // -------------------------

    /// Search for a key. Uses scoped borrows so we never keep a borrow while we reassign `node`.
    /// Complexity: O(log n).
    pub fn get(&self, key: &K) -> Option<V> {
        let mut node = self.root.clone();
        loop {
            // Scope a borrow to avoid holding it across reassignments.
            let next = {
                let n = node.borrow();
                match &*n {
                    Node::Internal(internal) => {
                        // find first key greater than the search key -> child index
                        let idx = internal
                            .keys
                            .iter()
                            .position(|k| key < k)
                            .unwrap_or(internal.keys.len());
                        // clone the Rc so we can drop the borrow before descending
                        Some(internal.children[idx].clone())
                    }
                    Node::Leaf(leaf) => {
                        // leaf scan (leaf size small in practice)
                        for kv in &leaf.entries {
                            if &kv.key == key {
                                return Some(kv.value.clone());
                            }
                        }
                        return None;
                    }
                }
            };

            // Move to next node (borrow from previous block was dropped already)
            if let Some(next_node) = next {
                node = next_node;
            } else {
                break;
            }
        }
        None
    }

    /// Insert key-value pair. Root splits are handled here.
    pub fn insert(&mut self, key: K, value: V) {
        // insert_recursive returns Option<(separator_key, right_child)> if the child was split
        if let Some((sep, right_child)) =
            Self::insert_recursive(self.root.clone(), key, value)
        {
            // root must be split -> create new internal root containing separator
            let new_root = InternalNode {
                keys: vec![sep],
                children: vec![self.root.clone(), right_child],
            };
            self.root = Rc::new(RefCell::new(Node::Internal(new_root)));
        }
    }

    /// Range scan (full scan) — follows leaf `next` pointers.
    pub fn scan_all(&self) -> Vec<(K, V)> {
        let mut out = Vec::new();

        // find leftmost leaf (scoped borrows)
        let mut node = self.root.clone();
        loop {
            let next = {
                let n = node.borrow();
                match &*n {
                    Node::Internal(internal) => Some(internal.children[0].clone()),
                    Node::Leaf(_) => None,
                }
            };
            if let Some(child) = next {
                node = child;
            } else {
                break;
            }
        }

        // traverse leaves and collect entries
        loop {
            let maybe_next = {
                let n = node.borrow();
                if let Node::Leaf(leaf) = &*n {
                    for kv in &leaf.entries {
                        out.push((kv.key.clone(), kv.value.clone()));
                    }
                    leaf.next.clone()
                } else {
                    None
                }
            };
            if let Some(next_node) = maybe_next {
                node = next_node;
            } else {
                break;
            }
        }

        out
    }

    // -------------------------
    // Internal helpers
    // -------------------------

    /// Recursively insert into the subtree rooted at `node`.
    ///
    /// Returns Some((separator_key, right_child)) if the given node split into two halves.
    /// The caller (parent) must insert the separator and new child pointer.
    fn insert_recursive(
        node: Rc<RefCell<Node<K, V>>>,
        key: K,
        value: V,
    ) -> Option<(K, Rc<RefCell<Node<K, V>>>)> {
        // We need to decide whether this node is Internal or Leaf.
        // For Internal nodes we must:
        //  1) determine child index (with an immutable borrow),
        //  2) clone that child Rc,
        //  3) drop the borrow, recurse on child,
        //  4) if child split, borrow_mut the internal and insert separator/child,
        //     and split the internal if needed.
        //
        // For Leaf nodes we borrow_mut to insert and possibly split.

        // First check node kind using a scoped immutable borrow.
        let is_internal = {
            let n = node.borrow();
            matches!(&*n, Node::Internal(_))
        };

        if is_internal {
            // get child index AND clone the child pointer while holding an immutable borrow,
            // but keep that borrow inside this small scope so we can drop it immediately.
            let child_rc = {
                let n = node.borrow();
                if let Node::Internal(internal) = &*n {
                    let idx = internal.keys.iter().position(|k| &key < k).unwrap_or(internal.keys.len());
                    internal.children[idx].clone()
                } else {
                    unreachable!()
                }
            };

            // Recurse into child (no borrows of the parent active here).
            let split = Self::insert_recursive(child_rc, key, value);

            // If child split, we must mutate the current internal node (borrow_mut).
            if let Some((sep, new_child)) = split {
                let mut n_mut = node.borrow_mut();
                if let Node::Internal(internal) = &mut *n_mut {
                    // Insert separator key and the new right child pointer just after the child we descended.
                    // Find the position again: separator should be inserted at first key >= sep
                    let pos = internal.keys.iter().position(|k| &sep <= k).unwrap_or(internal.keys.len());
                    internal.keys.insert(pos, sep.clone());
                    internal.children.insert(pos + 1, new_child);

                    // If internal has too many keys now, split it and return the promoted separator.
                    if internal.keys.len() > MAX_KEYS {
                        return Some(Self::split_internal(internal));
                    }
                } else {
                    unreachable!()
                }
            }
            None
        } else {
            // It's a leaf: mutate directly (we need exclusive access)
            let mut n_mut = node.borrow_mut();
            if let Node::Leaf(leaf) = &mut *n_mut {
                // Insert into sorted leaf.entries using binary_search for correctness and O(log m) local behavior.
                match leaf.entries.binary_search_by(|kv| kv.key.cmp(&key)) {
                    Ok(i) => {
                        // Key exists -> update value. This design overwrites duplicates.
                        leaf.entries[i].value = value;
                    }
                    Err(i) => {
                        leaf.entries.insert(i, KV { key, value });
                    }
                }

                // If leaf overflows (more than MAX_KEYS keys), split and return separator & new right leaf.
                if leaf.entries.len() > MAX_KEYS {
                    return Some(Self::split_leaf(leaf));
                }
                None
            } else {
                unreachable!()
            }
        }
    }

    /// Split a full leaf node in-place and return (separator_key, right_node_rc).
    ///
    /// The separator is the first key of the right node (smallest key in right leaf).
    /// We also hook up the linked-list pointers: left.next -> right, right.next -> old_left.next.
    fn split_leaf(leaf: &mut LeafNode<K, V>) -> (K, Rc<RefCell<Node<K, V>>>) {
        let mid = leaf.entries.len() / 2;
        // right_entries takes the latter half of entries
        let right_entries = leaf.entries.split_off(mid);
        let separator = right_entries[0].key.clone();

        // build right leaf node and point its next to the former next
        let right_leaf = Rc::new(RefCell::new(Node::Leaf(LeafNode {
            entries: right_entries,
            next: leaf.next.take(),
        })));

        // left leaf now points to new right leaf
        leaf.next = Some(right_leaf.clone());

        (separator, right_leaf)
    }

    /// Split a full internal node in-place and return (separator_key, right_node_rc).
    ///
    /// Left keys will be [0..mid), separator = keys[mid], right keys = (mid+1..end).
    /// Children are split at mid+1 accordingly.
    fn split_internal(internal: &mut InternalNode<K, V>) -> (K, Rc<RefCell<Node<K, V>>>) {
        let mid = internal.keys.len() / 2;
        // Clone separator to promote upward
        let separator = internal.keys[mid].clone();

        // right keys are keys after the separator (mid+1 .. end)
        let right_keys = internal.keys.split_off(mid + 1);
        // right children are children after mid+1
        let right_children = internal.children.split_off(mid + 1);

        // truncate left keys to the left side (0..mid)
        internal.keys.truncate(mid);
        // left children already truncated by split_off; left children length = mid+1

        let right_internal = InternalNode {
            keys: right_keys,
            children: right_children,
        };

        let right_node = Rc::new(RefCell::new(Node::Internal(right_internal)));
        (separator, right_node)
    }
}

// -------------------------
// Example usage (main)
// -------------------------
fn main() {
    let mut tree = BPlusTree::<i32, String>::new();

    // Insert some items — these will trigger splits for ORDER=4
    for i in 1..11 {
        tree.insert(i, format!("val{}", i));
    }

    // Lookup some keys
    println!("get(3) = {:?}", tree.get(&3));
    println!("get(99) = {:?}", tree.get(&99));

    // Full scan (in-order)
    let scan = tree.scan_all();
    println!("scan_all ({} entries):", scan.len());
    for (k, v) in scan {
        println!("  {} -> {}", k, v);
    }
}
