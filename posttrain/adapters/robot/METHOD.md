# Progress-guided policy refinement

[Paidex, §2.3](https://primotion-ai.github.io/Paidex/Paidex.pdf#page=5) uses the environment outcome to select rollouts and a progress model to assign credit to action segments within each rollout.

## Progress-based credit assignment

For each task, select ordered keyframes from a successful demonstration, including the final observation. Let $a_k$ be the assigned progress of keyframe $k$. The [Yuheng interface](yuheng_api.py) returns $p_{tk}$, the probability assigned to keyframe $k$ given the instruction, reference frames and current observation. [Progress estimation](progress.py) uses the mean and standard deviation of this distribution over the reference values.

$$
P_t=\sum_k p_{tk}a_k,\qquad
\sigma_t=\sqrt{\sum_k p_{tk}(a_k-P_t)^2}.
$$

For the actions executed between observations $t_i$ and $t_i+h_i$, compute the gain in uncertainty-adjusted progress.

$$
\Phi_t=P_t-\lambda\sigma_t,\qquad g_i=\Phi_{t_i+h_i}-\Phi_{t_i}.
$$

[Segment selection](dataset.py) uses the terminal outcome $R(\tau_i)$ and the local gain jointly.

$$
\mathcal{S}=\{i\mid R(\tau_i)=1,\ g_i\geq\delta\}.
$$

## Progress-weighted policy optimization

The policy objective is $J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]$. Training uses reward-weighted regression with a single flow head. Draw segments uniformly from $\mathcal S$ and compute

$$
w_i=\min(w_{\max},w_0+\alpha g_i),\qquad
\mathcal{L}_{\mathrm{post}}(\theta)=
\mathbb E_{i\sim\mathcal S}[w_i\ell_{\mathrm{flow}}(\theta;i)].
$$

For action chunk $A_i$, noise $\epsilon_i$ and flow time $u$, set $X_i=(1-u)\epsilon_i+uA_i$. The [flow objective](flow.py) averages the squared velocity error over the valid action coordinates $M_i$ of each segment. Conditioning $c_i$ includes the images, instruction and measured state at the segment start.

$$
\ell_{\mathrm{flow}}(\theta;i)=
\frac{1}{|M_i|}\sum_{j\in M_i}
\left[v_\theta(X_i,u,c_i)_j-(A_i-\epsilon_i)_j\right]^2.
$$

| Quantity | Code | Value |
|---|---|---:|
| Uncertainty penalty $\lambda$ | `LAMBDA` | 0.5 |
| Expert correction horizon | `EXPERT_STEPS` | 16 control steps |
| Autonomous horizon | `AUTO_STEPS` | Up to 24 control steps |
| Minimum gain $\delta$ | `DELTA` | 0.008 |
| Weight intercept $w_0$ | `W0` | 1 |
| Gain coefficient $\alpha$ | `ALPHA` | 4 |
| Maximum weight $w_{\max}$ | `W_MAX` | 1.7 |

An adjusted gain of 0.145 yields a weight of 1.58. A segment with zero net gain falls below the selection threshold. The updated policy collects the next round of rollouts. Yuheng runs offline between rounds.
