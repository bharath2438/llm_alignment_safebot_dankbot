## Training a Safebot and Dankbot using LLM Alignment

Pretrained and finetuned LLMs are adept at various language processing tasks. They generate grammatically and semantically coherent responses to user queries, but often lack alignment towards human-like sentences. In this project, we do alignment with two small open-source LLMs using four different popular methods: 1) Reinforcement Learning from Human Feedback (RLHF), 2) Direct Preference Optimization (DPO), 3) Reinforcement Learning with Verifiable Rewards (RLVR), and 4) Grouped Reward Preference Optimization (GRPO). The goal is to build distinct AI personalities and see how reward design affects the model behavior.

P.S: The contents of each file are directly copied from a jupyter notebook, so directly run the files carefully. However, the functions can be used. Dolly-15k and PKU-SafeRLHF-10k need to be downloaded.
