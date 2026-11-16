"""The two agents behind one interface.

    agent.obs_type            "table" (Q-learning) or "features" (PPO)
    agent.train(env, budget, on_step)   on_step(decisions_done) is called after every decision
    agent.act(obs)            evaluation action: greedy Q / most likely PPO action
    agent.explain(obs)        dict with the 5 action values (Q-values or PPO probabilities) and V
    agent.save(dir) / load(dir)
"""
import json
from pathlib import Path

import numpy as np

from . import config as C

# train_ties: how greedy ties are broken during training ("first" = NOOP, "random").
# Evaluation always breaks ties towards NOOP (prediction sheet A5). q_init: initial table value.
Q_DEFAULTS = dict(alpha=0.1, gamma=0.99, eps_start=1.0, eps_end=0.05, eps_decay_frac=0.5,
                  train_ties="first", q_init=0.0, lam=0.9)
# lam > 0: Watkins's Q(lambda) with replacing traces (traces are cut after an exploratory action);
# lam = 0 is plain one-step Q-learning. Default changed from 0 to 0.9 on 15.11.2026 after the pilot
# (one-step Q-learning reached 0 % greedy success in all 10 variants tried). Log in Section 4.
PPO_DEFAULTS = dict(learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99,
                    gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5, net_arch=[64, 64])


# Tabular Q(λ) agent: one row per discretised state (env.py), 5 action values per row.
class QLearningAgent:
    obs_type = "table"

    # Q-table filled with q_init; hp overrides Q_DEFAULTS.
    def __init__(self, n_states, seed=0, **hp):
        self.hp = {**Q_DEFAULTS, **hp}
        self.q = np.full((n_states, C.N_ACTIONS), float(self.hp["q_init"]))
        self.visits = np.zeros(n_states, np.int64)        # decisions taken in each row (State 2 check)
        self.rng = np.random.default_rng(seed)

    # Exploration rate: falls linearly from eps_start to eps_end over the first eps_decay_frac of training.
    def epsilon(self, t, budget):
        h = self.hp
        frac = min(t / (h["eps_decay_frac"] * budget), 1.0) if h["eps_decay_frac"] > 0 else 1.0
        return h["eps_start"] + frac * (h["eps_end"] - h["eps_start"])

    # Evaluation action: greedy, no exploration.
    def act(self, s):
        return int(np.argmax(self.q[s]))   # ties -> first action (NOOP), as stated in A5

    # The row's 5 Q-values, its max (V) and visit count, for the traces.
    def explain(self, s):
        return dict(values=self.q[s].copy(), kind="q", v=float(self.q[s].max()), visits=int(self.visits[s]))

    def _training_action(self, s, eps):
        """epsilon-greedy; greedy ties go to NOOP or to a random tied action (train_ties)."""
        if self.rng.random() < eps:
            return int(self.rng.integers(C.N_ACTIONS))
        if self.hp["train_ties"] == "random":
            best = np.flatnonzero(self.q[s] == self.q[s].max())
            return int(best[0] if len(best) == 1 else self.rng.choice(best))
        return int(np.argmax(self.q[s]))

    def train(self, env, budget, on_step=None, seed=0):
        """Watkins's Q(lambda) with replacing traces; lam = 0 is one-step Q-learning."""
        alpha, gamma, lam = self.hp["alpha"], self.hp["gamma"], float(self.hp["lam"])
        trace = {}                 # (state, action) -> eligibility; only used when lam > 0
        TRACE_MIN = 1e-3           # drop traces below this: ~100 decisions (tuned gamma*lam), ~60 (defaults)

        s, _ = env.reset(seed=seed)
        for t in range(budget):
            a = self._training_action(s, self.epsilon(t, budget))
            s2, r, term, trunc, _ = env.step(a)
            self.visits[s] += 1

            # TD error. Terminal (success/failure): no bootstrap. Timeout: bootstrap, the task did not end.
            target = r if term else r + gamma * self.q[s2].max()
            delta = target - self.q[s, a]

            if lam == 0:
                self.q[s, a] += alpha * delta
            else:
                if self.q[s, a] < self.q[s].max():           # exploratory action: cut all traces (Watkins)
                    trace.clear()
                for key in [k for k in trace if k[0] == s]:  # replacing traces: one entry per state
                    del trace[key]
                trace[(s, a)] = 1.0
                for key in list(trace):                      # update every recently visited state-action
                    self.q[key] += alpha * delta * trace[key]
                    trace[key] *= gamma * lam
                    if trace[key] < TRACE_MIN:
                        del trace[key]

            s = s2
            if term or trunc:
                s, _ = env.reset()
                trace.clear()
            if on_step:
                on_step(t + 1)

    # Writes q_table.npz (values + visit counts) and hp.json.
    def save(self, d):
        d = Path(d)
        np.savez_compressed(d / "q_table.npz", q=self.q, visits=self.visits)
        (d / "hp.json").write_text(json.dumps(self.hp, indent=1))

    # Rebuilds a trained agent from the files save() wrote.
    @classmethod
    def load(cls, d):
        d = Path(d)
        z = np.load(d / "q_table.npz")
        a = cls(len(z["q"]), **json.loads((d / "hp.json").read_text()))
        a.q, a.visits = z["q"], z["visits"]
        return a


# PPO from Stable-Baselines3 (MLP policy) on the feature vector from env.py.
class PPOAgent:
    obs_type = "features"

    # The SB3 model is built once an environment is given (it needs the input and action sizes).
    def __init__(self, env=None, seed=0, **hp):
        self.hp = {**PPO_DEFAULTS, **hp}
        self.seed = seed
        self.model = None
        if env is not None:
            self._build(env)

    # Creates the SB3 PPO model on CPU with this agent's hyperparameters.
    def _build(self, env):
        from stable_baselines3 import PPO
        h = dict(self.hp)
        net = h.pop("net_arch")
        self.model = PPO("MlpPolicy", env, seed=self.seed, device="cpu", verbose=0,
                         policy_kwargs=dict(net_arch=net), **h)

    # Evaluation action: the most likely action (deterministic).
    def act(self, obs):
        a, _ = self.model.predict(obs, deterministic=True)
        return int(a)

    # The policy's 5 action probabilities and its value estimate V, for the traces.
    def explain(self, obs):
        import torch
        pol = self.model.policy
        with torch.no_grad():
            o, _ = pol.obs_to_tensor(obs)
            probs = pol.get_distribution(o).distribution.probs[0].cpu().numpy()
            v = float(pol.predict_values(o)[0, 0])
        return dict(values=probs, kind="prob", v=v)

    # Trains for exactly `budget` decisions; on_step runs the periodic tests.
    def train(self, env, budget, on_step=None, seed=0):
        from stable_baselines3.common.callbacks import BaseCallback

        # SB3 callback: reports progress after every decision and stops at the budget.
        class _CB(BaseCallback):
            def _on_step(cb):
                if on_step:
                    on_step(cb.num_timesteps)
                # stop at exactly `budget` decisions (the unfinished last batch is not used)
                return cb.num_timesteps < budget

        if self.model is None:
            self._build(env)
        self.model.learn(total_timesteps=budget, callback=_CB())

    # Writes ppo.zip and hp.json.
    def save(self, d):
        d = Path(d)
        self.model.save(d / "ppo")
        (d / "hp.json").write_text(json.dumps(self.hp, indent=1))

    # Rebuilds a trained agent from the files save() wrote.
    @classmethod
    def load(cls, d):
        from stable_baselines3 import PPO
        d = Path(d)
        a = cls(**json.loads((d / "hp.json").read_text()))
        a.model = PPO.load(d / "ppo", device="cpu")
        return a
