//! Strongly connected components of directed policy and search graphs.

#[derive(Clone, Copy, Default)]
struct Visit {
    // Discovery numbers start at one. Zero marks a vertex we haven't entered.
    index: usize,
    low_link: usize,
    active: bool,
}

/// Visit each component once in DFS completion order, including isolated vertices.
/// Tarjan's algorithm needs no reverse graph. An explicit stack handles long paths.
///
/// # Panics
///
/// Every edge must name a vertex in `0..edges.len()`.
pub fn visit_strongly_connected_components(edges: &[Vec<usize>], mut visit: impl FnMut(&[usize])) {
    let mut vertices = vec![Visit::default(); edges.len()];
    let mut next_index = 1;
    let mut active = Vec::new();
    let mut stack = Vec::new();

    for root in 0..edges.len() {
        if vertices[root].index != 0 {
            continue;
        }
        stack.push((root, edges[root].as_slice()));
        while let Some((node, remaining)) = stack.pop() {
            if vertices[node].index == 0 {
                vertices[node] = Visit {
                    index: next_index,
                    low_link: next_index,
                    active: true,
                };
                next_index += 1;
                active.push(node);
            }

            if let Some((&child, rest)) = remaining.split_first() {
                stack.push((node, rest));
                if vertices[child].index == 0 {
                    stack.push((child, edges[child].as_slice()));
                } else if vertices[child].active {
                    vertices[node].low_link = vertices[node].low_link.min(vertices[child].index);
                }
                continue;
            }

            let Visit {
                index, low_link, ..
            } = vertices[node];
            if let Some(&(parent, _)) = stack.last() {
                vertices[parent].low_link = vertices[parent].low_link.min(low_link);
            }
            if index == low_link {
                // The active suffix from this root is exactly its component.
                let start = active
                    .iter()
                    .rposition(|&v| v == node)
                    .expect("active root");
                visit(&active[start..]);
                for v in active.drain(start..) {
                    vertices[v].active = false;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_small_graph_matches_mutual_reachability() {
        for n in 0..=3 {
            for mask in 0..1_usize << (n * n) {
                let mut edges = vec![Vec::new(); n];
                let mut reachable = vec![vec![false; n]; n];
                for (from, row) in edges.iter_mut().enumerate() {
                    reachable[from][from] = true;
                    for (to, connected) in reachable[from].iter_mut().enumerate() {
                        if mask & (1 << (from * n + to)) != 0 {
                            row.push(to);
                            *connected = true;
                        }
                    }
                }
                for via in 0..n {
                    for from in 0..n {
                        for to in 0..n {
                            reachable[from][to] |= reachable[from][via] && reachable[via][to];
                        }
                    }
                }

                let mut component = vec![None; n];
                let mut next = 0;
                visit_strongly_connected_components(&edges, |members| {
                    assert!(!members.is_empty());
                    for &v in members {
                        assert_eq!(component[v].replace(next), None, "duplicate member");
                    }
                    next += 1;
                });
                for i in 0..n {
                    assert!(component[i].is_some());
                    for j in 0..n {
                        assert_eq!(
                            component[i] == component[j],
                            reachable[i][j] && reachable[j][i],
                            "graph {edges:?}, vertices {i}, {j}"
                        );
                        if reachable[i][j] {
                            assert!(component[i] >= component[j], "successors precede parents");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_deep_path_into_a_cycle_needs_no_recursion() {
        const LEN: usize = 50_000;
        let mut edges = (1..LEN).map(|next| vec![next]).collect::<Vec<_>>();
        edges.push(vec![LEN / 2, LEN / 2]);
        let mut count = 0;
        visit_strongly_connected_components(&edges, |members| {
            if count == 0 {
                assert_eq!(members.len(), LEN / 2);
            } else {
                assert_eq!(members, [LEN / 2 - count]);
            }
            count += 1;
        });
        assert_eq!(count, LEN / 2 + 1);
    }
}
