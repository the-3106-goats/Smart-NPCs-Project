# Belief-Driven NPCs Group Project

### COMP 3106 (Fall 2026)
### Group Members: Aarjo Das, Abhishek Sinha, Krish Mediratta

NPCs participate in mystery scenarios where their answers are bounded by what they actually know and believe.
Each NPC has a partial, uncertain, and sometimes incorrect belief state modelled with Bayesian networks and probabilities.
An external LLM is used only to phrase a chosen response, never to compute it.

Project Report: [https://docs.google.com/document/d/1-p6DU6cdsSfA-vlw8l6n-lwsCTl0SWMd4wuol_FnGuY/edit?usp=sharing](https://docs.google.com/document/d/1-p6DU6cdsSfA-vlw8l6n-lwsCTl0SWMd4wuol_FnGuY/edit?usp=sharing)

Project Demonstration Slides: https://docs.google.com/presentation/d/1RqtUxbtuvHPCN1CgYOgTfoJ8Wjr_Rk3DouNE8mewwLQ/edit?usp=sharing

---

# Requirements

- `pytest==9.2.0`
- `sentence-transformers==6.3.0`
- `google-genai>=2.26.0`
- `rich==15.0.0`
- `matplotlib==3.11.2`

---

# Developer / Tester Instructions

## 1. Environment Setup

Create a virtual or Conda environment with Python 3.11+ and install the dependencies:

```bash
conda create -n comp3106_project python=3.11 -y
conda activate comp3106_project
pip install -r requirements.txt
```

If you want to run the Gemini LLM formatter or LLM evaluation baselines, set your API key (and optionally override the model):

```bash
export GEMINI_API_KEY="your-api-key-here"
# Optional:
export GEMINI_MODEL="gemini-2.5-flash"
```

## 2. Run the Test Suite

Run all unit and end-to-end tests with:

```bash
python -m pytest -v
```

## 3. Play the Interactive Dual-Pane CLI

Launch the game on any of the three worlds in `worlds/` (`hollowPine.json`, `lebronSecretSauce.json`, or `hollowPinev2.json`):

```bash
# Offline / deterministic template mode (no API key required)
python -m BeliefNPC.main worlds/hollowPine.json --no-llm

# With Gemini LLM phrasing (requires GEMINI_API_KEY)
python -m BeliefNPC.main worlds/hollowPine.json
```

Inside the CLI, use:
- `move <location_id>` — move to a connected room
- `talk <npc_id>` — select an NPC in the current room
- `gossip [rounds]` — propagate rumours across the social graph
- `clues` — view discovered facts
- `quit` — exit
- Or type any free-text question or statement to converse with the active NPC.

## 4. Inspect NPC Beliefs Directly

Use the belief explorer to inspect an NPC's starting beliefs or simulate telling them clues:

```bash
python -m BeliefNPC.explore worlds/hollowPine.json
python -m BeliefNPC.explore worlds/hollowPine.json --npc sadie --tell micah_at_poker_until_one=true@0.9 --tell strauss_left_poker_early=true@0.9
```

## 5. Run Evaluation & Generate Figures

Run the question-set evaluation, gossip/scenario experiments, and generate report figures:

```bash
# Offline systems only (add --llm to include LLM baselines + judge)
python -m BeliefNPC.evaluate worlds/hollowPine.json data/questions_hollowPine.json

# Gossip propagation and belief-update scenario experiments
python -m BeliefNPC.experiments worlds/hollowPine.json

# Generate PNG/PDF figures into figures/ from results/
python -m BeliefNPC.figures --results results --out figures
```
