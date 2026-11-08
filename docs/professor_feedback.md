# Professor feedback on proposal v1 (verbatim)

From: Anwar (course instructor), on the Oct 2026 proposal (`reference/proposal_v1.tex`). The revised design in `docs/02_privacy_design.md` and `reference/proposal_v2.tex` addresses each point.

> Hi,
> Just read through the proposal. Looks good to me overall! A few thoughts and suggestions below.
> Before getting started, you need to clarify a few things. First, the threat model: who is the "joining attacker," and what can they access? Do they see the individual experts and routers, or only the merged model? Second, the privacy unit: per-example DP-SGD and a privacy budget per data owner provide different guarantees. Third, the compute budget. Training full experts with DP-SGD can be expensive, so maybe consider using LoRA experts.
> Also, keep in mind that routing itself can leak information. Sending a query to expert i may reveal something about owner data, regardless of whether the expert weights are protected.
> One approach missing from your list is PATE (Papernot et al.). It has a similar structure to FlexOlmo: separate datasets, a model trained on each, and some form of aggregation. The difference is where privacy is enforced. In PATE, the teacher models remain private, and only noisy aggregate predictions are used to train a public student. This is a useful comparison for RQ2 because your current candidates mix training-time privacy, such as DP-SGD, with privacy mechanisms applied when releasing the model, without clearly distinguishing them.
> You could consider a PATE-style approach as a fourth candidate, where the experts are distilled into a single public model rather than publishing individual experts and routers. Similar ideas have been explored for language models, including SeqPATE. The trade-off is that you lose much of FlexOlmo's modularity and ability to opt out, which would be interesting to evaluate.
> One important point is that PATE benefits from agreement among teachers, while FlexOlmo is designed to route queries to different experts rather than combine their predictions.
> Best,
> Anwar

## How each point is addressed (summary)
- Threat model → A1 black-box / A2 white-box joining owner; merged = all experts (concatenation); post-processing proposition.
- Privacy unit → example-level (document) DP with per-owner accounting; owner-level DP out of scope.
- Compute → LoRA experts on a ~1B base; LoRA vs full-FFN parity check.
- Routing leakage → router inside DP mechanism (R2+), routing-score MIA, recipe R1 isolates it; property leakage/query privacy declared out of scope.
- PATE → per-owner PATE (teachers = shards of one owner → consensus; student merges like any expert, keeps modularity); agreement diagnostic shows why global PATE fails.
