# Worked measurement and decision

Use this example when turning repeated runtime measurements into a decision. All numbers below
are **synthetic teaching data**, not measurements of a repository or evidence for adopting code.
Follow [measurement methods](measurement.md) for harness discovery, artifacts and timing boundaries.

## 1. Fix the comparison before collecting data

Suppose A is the preserved baseline executable and B changes one implementation detail. Each run
completes the same fixed replay of 1,000,000 records at the same timed boundary. Required outputs
must match a checked reference; failed, shortened or semantically different work cannot enter the
timing comparison. Retain full output evidence as appropriate; a matching digest alone does not
establish the reference's correctness.

For this example only, predeclare a useful improvement as at least **3% less elapsed time**, with
the lower end of a two-sided 95% interval exceeding 3%. Correctness, representative/held-out cases
and the agreed memory limits must also pass before adoption. These thresholds and the six-block
budget illustrate a decision, not defaults for every project. Choose the metric, estimator, sample
budget, uncertainty method, order, warm-up and rejection rules for the actual task before running.

Each block contains four executions, alternating ABBA and BAAB across blocks. Use the same replay
and reset/cache protocol for every execution. Symmetric positions reduce sensitivity to smooth
within-block drift; they do not remove nonlinear drift, carryover or interference. Separate
processes are not automatically independent. Record timestamps, order and host conditions.

Keep the block as the analysis unit. The two executions per variant help balance order; they do
not create four independent estimates of the A/B effect. Criterion's internal samples/iterations
also do not increase the number of independent blocks. A Criterion result can supply a consistently
defined per-run estimate; this example instead uses wall time for fixed work.

## 2. Inspect the raw blocks and calculate the effect

Times are milliseconds, listed in execution order. All runs are valid and complete the same work;
there are no omitted blocks in this example.

| Block | Order | Run 1 | Run 2 | Run 3 | Run 4 | Mean A | Mean B |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | ABBA | 100 | 95 | 97 | 102 | 101 | 96 |
| 2 | BAAB | 97 | 102 | 104 | 99 | 103 | 98 |
| 3 | ABBA | 104 | 98 | 100 | 106 | 105 | 99 |
| 4 | BAAB | 101 | 106 | 108 | 103 | 107 | 102 |
| 5 | ABBA | 108 | 102 | 104 | 110 | 109 | 103 |
| 6 | BAAB | 104 | 110 | 112 | 106 | 111 | 105 |

For block `i`, average its two A times and two B times, then calculate `r_i = mean_B_i / mean_A_i`.
For example, block 1 has `r_1 = 96 / 101`, or **4.95% less time**. Average paired effects rather
than pairing unrelated runs, selecting best runs, or changing weights after seeing results.

Here the chosen overall estimator is the geometric mean of the block time ratios. Each equal-work
block gets equal weight. State this choice: it differs from the ratio of pooled arithmetic means
and from the arithmetic mean of percentage savings. For different workloads, choose and declare
weights that represent the intended workload mix rather than silently averaging unlike tasks.

```text
x_i = ln(r_i)
m = mean(x_i)
s = sample_standard_deviation(x_i)       # denominator n - 1
h = t_critical * s / sqrt(n)

estimated time saving (%) = 100 * (1 - exp(m))
interval for saving (%) = [100 * (1 - exp(m + h)),
                           100 * (1 - exp(m - h))]
```

This illustrative Student-t interval assumes independent block log-ratios with an approximately
normal distribution. Use `n - 1` degrees of freedom: here `n = 6` and the two-sided 95% critical
value is approximately `2.571`. The calculation gives **5.18% less time**, with an interval of
**4.75% to 5.62%**. Raw arithmetic means are A = **106 ms** and B = **100.5 ms**; block savings
range from **4.67% to 5.71%**. That range describes observed dispersion, not a confidence interval.

The interval concerns the mean log-ratio under those assumptions, transformed to time saving;
it is not a bound on every future run, a tail-latency guarantee or uncertainty about correctness.
Six blocks cannot establish the assumptions. Inspect order effects, time trends and residuals;
if independence or distribution assumptions are implausible, change the collection/analysis design
or label the interval unreliable. More iterations inside a correlated run do not repair that.
Use an appropriate established analysis for session/host clusters or other dependence; do not
treat correlated observations as additional independent samples.

## 3. Check drift and the method's resolution

A's block means rise from 101 to 111 ms, approximately **9.90%**. B also slows over the sequence.
Comparing an early A with a late B would confound code and time. Inspect the host record and both
orders: geometric savings are **5.39%** for ABBA and **4.98%** for BAAB, with overlapping individual
block effects. That inspection establishes neither independence nor absence of an order effect;
balanced pairing helps with smooth drift but does not establish that the host is stable.
If a known interference event meets a predeclared rejection rule, retain and mark the entire
affected block, not just its slow variant. Do not silently remove thermal throttling or other
conditions representative of the deployment workload.

For a small or suspicious effect, run the **same preserved A executable** under both labels using
the same order/collection protocol. An illustrative six-block A/A control yields paired mean
times `(100, 100.2)`, `(101, 100.8)`, `(103, 103.3)`, `(105, 104.8)`, `(108, 108.4)`, and
`(110, 109.9)` ms. Apparent savings range from **-0.37% to +0.20%**. This is a method sanity check,
not a formal noise ceiling. Preserve its raw executions too in a real experiment. A persistent
label/order effect calls for repairing the protocol; do not subtract its percentage from A/B.
Repeat the old binary under current conditions when historical results shift, and preserve both
historical and current observations.

**Example conclusion:** within the assumed model, this fixed-task timing gate passes because the
lower interval endpoint exceeds the predeclared 3% requirement. Continue to held-out/representative
tasks and correctness/resource gates. Adopt only if those also pass. A timing gate alone supports
no whole-application, cross-machine or universal improvement claim.

## 4. Recognize an inconclusive result

Consider an alternative synthetic outcome under the same predeclared protocol. This is a separate
teaching case, not additional data to combine with or select instead of the first outcome.

| Block | Order | Run 1 | Run 2 | Run 3 | Run 4 | Mean A | Mean B |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | ABBA | 100 | 102 | 104 | 102 | 101 | 103 |
| 2 | BAAB | 98 | 102 | 104 | 100 | 103 | 99 |
| 3 | ABBA | 104 | 107 | 109 | 106 | 105 | 108 |
| 4 | BAAB | 102 | 106 | 108 | 104 | 107 | 103 |
| 5 | ABBA | 108 | 110 | 112 | 110 | 109 | 111 |
| 6 | BAAB | 105 | 110 | 112 | 107 | 111 | 106 |

The same calculation gives **0.96% less time**, with a nominal interval of **-2.74% to +4.52%**.
Arithmetic means are A = **106 ms** and B = **105 ms**. Every ABBA block shows a slowdown, while
every BAAB block improves: grouped geometric savings are **-2.22%** and **+4.04%**, respectively.
This pattern calls for investigating order/carryover and time-dependent conditions. The pooled
interval's assumptions remain questionable even though its arithmetic is correct. Revisit reset,
warm-up and order assignment in a separately planned experiment; a fresh process alone does not
reset every host/cache effect.

Even taking that interval at face value, it includes a slowdown, no change and a practically
useful gain. Report **inconclusive** and retain the incumbent for this performance decision.
Failure to detect improvement does not establish equivalence.

Stop at the planned budget. If the decision still matters, diagnose noise and predeclare a new
bounded confirmation experiment; retain the original outcome. Do not append runs until a desired
interval appears, pool sessions without accounting for their structure, or adopt the best result
after trying many variants. Confirm a selected candidate on fresh held-out runs and disclose the
selection. These directions supplement the existing evidence checklist; no new report template
or automatic adoption rule is required.

## Statistical references

- NIST: [paired observations](https://www.itl.nist.gov/div898/handbook/eda/section3/eda353.htm).
- NIST: [confidence limits for a mean](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm) and [Student-t critical values](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm). The interval above applies that mean formula to block log-ratios; its assumptions and scope still need justification for actual measurements.
