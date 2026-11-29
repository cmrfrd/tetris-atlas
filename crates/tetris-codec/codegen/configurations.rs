//! Native configurations used by the public examples, regression tests and fixed benchmarks.
//! Other supported parameters retain the same const constructor.

/// Enumerates registered geometries without constructing a universal runtime pool.
pub fn registered() -> Vec<(usize, usize, usize)> {
    let mut configs = Vec::new();
    for rows in 4..=6 {
        for holes in 0..=4 {
            configs.push((10, rows, holes));
        }
    }

    // Narrow and tall cases exercise skipped variables, integer widths and engine limits.
    configs.extend([
        (1, 2, 0),
        (1, 3, 2),
        (1, 28, 0),
        (1, 29, 0),
        (1, 30, 0),
        (1, 31, 0),
        (2, 3, 1),
        (3, 2, 2),
        (3, 3, 2),
        (4, 2, 1),
        (4, 3, 2),
        (4, 4, 0),
        (5, 2, 1),
        (5, 2, 4),
        (5, 3, 0),
        (5, 3, 1),
        (5, 3, 2),
        (5, 3, 3),
        (5, 3, 4),
        (5, 4, 1),
        (6, 2, 1),
        (6, 3, 2),
        (6, 4, 1),
        (6, 4, 2),
        (6, 4, 3),
        (6, 4, 4),
        (7, 3, 1),
        (7, 7, 1),
        (9, 20, 0),
        (10, 2, 0),
        (10, 2, 1),
        (10, 2, 2),
        (10, 2, 4),
        (14, 10, 0),
        (10, 20, 0),
    ]);
    configs.sort_unstable();
    configs.dedup();
    configs
}
