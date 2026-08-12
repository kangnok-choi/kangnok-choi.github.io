---
title: Polar Coordinate Syntax
---

# Polar Coordinate Syntax

##### _Diego-Simón et al._ A polar coordinate system represents syntax in large language models _(2024 NeurIPS)_

## 이 논문이 하고 싶은것

LLM이 syntax를 잘 배웠다는 것을 어케 보여주지?

syntax: 문장에서 각 토큰들의 역할(eg. 주어, 목적어 ...)

- LLM의 임베딩: 벡터
- syntax: tree-like structures(관계가 있음)

둘을 이어주는 polar probe $f$를 제안.

## syntax(UD)

<figure markdown="span">![UD dependency tree 예시](post_images/polar_coordinate_syntax/ud_example.png){ width="1116" }</figure>

UD의 특징

1. 토큰 간의 관계가 있음
2. 토큰 끼리 무슨 관계인지 보여줌
3. 관계에서의 방향이 있음.

## 앞선 연구(structure probe)

앞선 연구에서는 토큰 간의 관계가 있다는것만 보여줌.

어떻게? → 두 토큰 임베딩의 차인 edge embedding $\mathbf{s}_{i,j}$ (식 1)을, syntax tree 거리에 맞게 투영하는 linear transform $\mathbf{B}_S:\mathbb{R}^k \mapsto \mathbb{R}^{k'}$ 를 학습시킴.

$$
\mathbf{s}_{i,j} = \mathbf{h}_i - \mathbf{h}_j \in \mathbb{R}^k \tag{1}
$$

그럼 predicted distance $\hat{d}$ 은 (2)와 같이 — projected edge embedding의 **squared Euclidean distance**로 — 정의하고,

$$
\hat{d}(\mathbf{h}_i, \mathbf{h}_j) := \lVert \mathbf{B}_S\, \mathbf{s}_{i,j} \rVert^2 \tag{2}
$$

loss는 tree에서의 실제 거리 $d$ 와 $\hat{d}$ 의 차이를, 같은 문장 안 모든 토큰 쌍 $\Omega_S$ 에 대해 L1으로 맞춤 (식 3).

$$
\mathcal{L}_S = \frac{1}{|\Omega_S|} \sum_{(w_i, w_j) \in \Omega_S} \bigl| d(w_i, w_j) - \hat{d}(w_i, w_j) \bigr| \tag{3}
$$

<figure markdown="span">![Structural Probe 도식](post_images/polar_coordinate_syntax/structural_probe.png){ width="302" }</figure>

이 방식의 문제점

1. the cat chase the mouse랑 the mouse chase the cat을 구분 못함
2. 토큰끼리 무슨 관계인지 안 보여줌
3. 방향성이 없음.

## 얘네가 한거: Angular Probe 도입

목적: syntactic type 구별

핵심 도구는 **cosine similarity** $\measuredangle(\mathbf{x},\mathbf{y}) = \dfrac{\mathbf{x}\cdot\mathbf{y}}{\lVert\mathbf{x}\rVert\,\lVert\mathbf{y}\rVert}$. Angular Probe는 edge embedding에 또 다른 linear transform $\mathbf{B}_A$ 를 씌워 아래 contrastive loss를 최소화:

$$
\mathcal{L}_A = \frac{1}{|\Omega_A|} \sum_{\mathbf{s},\mathbf{s}' \in \Omega_A} \Bigl( \measuredangle(\mathbf{B}_A\mathbf{s},\, \mathbf{B}_A\mathbf{s}') - \mathbf{1}\bigl[t(\mathbf{s}) = t(\mathbf{s}')\bigr] \Bigr)^2 \tag{4}
$$

syntactically connected words에 대해
같은 type이면 similarity가 비슷하게(→1), 다른 type이면 similarity가 낮아지게(→0) 학습.
($\Omega_A$ = 구문적으로 연결된 토큰 쌍의 edge embedding 집합, $t(\mathbf{s})$ = 그 쌍의 관계 type, $\mathbf{1}[\cdot]$ = 지시함수)

type을 결정하는 함수 $\hat{t}$ 은 하나의 타입만 모아둔 prototype $\mathbf{V}_c$ 들과 비교해서 가장 비슷한 놈의 $c$ 로 결정 (부호는 무시하니 절댓값):

$$
\mathbf{V}_c = \sum_{\mathbf{s} \in \Omega_A^{(c)}} \mathbf{B}_A\mathbf{s}, \qquad \Omega_A^{(c)} = \{\mathbf{s} \in \Omega_A \mid t(\mathbf{s}) = c\} \tag{5}
$$

$$
\hat{t}(\mathbf{h}_i, \mathbf{h}_j) := \operatorname*{arg\,max}_{c} \bigl| \measuredangle(\mathbf{B}_A\mathbf{s}_{i,j},\, \mathbf{V}_c) \bigr| \tag{6}
$$

방향은 이제 cosine similarity의 부호(음수/양수)로 판단 — 양수면 head가 $\mathbf{h}_i$, 음수면 $\mathbf{h}_j$:

$$
\hat{u}(\mathbf{h}_i, \mathbf{h}_j) :=
\begin{cases}
\mathbf{h}_i & \text{if } \measuredangle(\mathbf{B}_A\mathbf{s}_{i,j},\, \mathbf{V}_{\hat{t}(\mathbf{h}_i,\mathbf{h}_j)}) \geq 0 \\
\mathbf{h}_j & \text{if } \measuredangle(\mathbf{B}_A\mathbf{s}_{i,j},\, \mathbf{V}_{\hat{t}(\mathbf{h}_i,\mathbf{h}_j)}) < 0
\end{cases} \tag{7}
$$

## 최종 polar probe: structure probe와 angular probe 짬뽕

structural loss(거리)와 angular loss(방향)를 **하나의** linear transform $\mathbf{B}_P$ 로 동시에 최소화 — $\lambda$ 로 angular 항의 비중을 조절:

$$
\operatorname*{arg\,min}_{\mathbf{B}_P} \; \mathcal{L}_S + \lambda \mathcal{L}_A \tag{11}
$$

## 실험

### data

- UD English-EWT
- controlled dataset: 짧은 문장, 절이 추가된 문장, 길어진 문장.
  -> 문장이 복잡해져도 syntax가 잘 파악되는지 보기 위해
  - Short: “The book fascinates my teacher”
  - Relative clause: “The book that the boy reads fascinates my teacher”
  - Long-nested: “The book that the boy besides the car reads fascinates my teacher”

### Training

- Mistral-7B-v0.1 and Llama-2-7b-hf의 activation
- BERT-large도 비교 대상으로 함께 프로빙

### evaluation

1. 관계가 있는지 없는지: Undirected Unlabeled Attachment Score (UUAS).
2. type을 맞혔는지: AUC, Dependency Type Accuracy, Dependency Type Balanced Accuracy
3. 1+2: Labeled Attachment Score (LAS)

baseline: no probe(raw activation), structure probe, polar probe

## 결과

전반적으로 Polar Probe는 Structural Probe 대비 **LAS(관계+type 동시 정답) 기준 약 2배**(Llama-2-7b-hf 레이어 전반에서 약 90% 향상) 성능을 낸다.

### dependency type으로 잘 변환되었다

pca 결과
<figure markdown="span">![dependency type PCA](post_images/polar_coordinate_syntax/pca_types.png){ width="661" }</figure>

### dependency type 잘 맞춘다

<figure markdown="span">![Dependency Type evaluation](post_images/polar_coordinate_syntax/type_accuracy.png){ width="519" }</figure>

Llama-2-7b-hf layer 16 기준 Polar Probe가 **AUC 95%** 로 Structural Probe(**74%**)를 크게 앞선다.

또 신기하게 no probe에서도 잘 맞추는데, 이는 임베딩 내에서 어느 정도 문법 지식이 들어갔음을 보이는 것이라고 해석

### polar probe의 dimension을 크게 해서 잘하는건 아님

<figure markdown="span">![Polar Probe dimension ablation](post_images/polar_coordinate_syntax/dimension_ablation.png){ width="1093" }</figure>

### controlled sentence

<figure markdown="span">![controlled sentence 결과](post_images/polar_coordinate_syntax/controlled_sentence.png){ width="1144" }</figure>

문장이 복잡해져도, type 잘 맞춘다 함. -> 글쎄...

왜 수치로는 안 보여줌?
또 추가 한 부분에서 관계 틀리는데, 복잡해지면 못맞추는거 같은데

### 최신·대형 모델일수록 polar 구조가 뚜렷

모델 패밀리·크기를 바꿔가며 Polar Probe 성능(EN-EWT)을 비교하면, 더 크고 최신인 모델일수록 성능이 높다. syntax의 극좌표 구조가 프론티어 모델에서 더 또렷하게 나타난다는 뜻.

<figure markdown="span">![Figure 6: Polar Probe performance across model families and sizes](post_images/polar_coordinate_syntax/figure6_family_performance.svg){ width="85%" }</figure>
