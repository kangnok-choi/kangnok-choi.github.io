---
title: Same Neurons, Different Languages
---

# Same Neurons, Different Languages

##### _Stanczak et al._ Same Neurons, Different Languages: Probing Morphosyntax in Multilingual Pre-trained Models _(2022 NAACL)_

## 1. 이 논문이 보이고 싶은 것

> 언어마다 문법에 비슷한 부분이 있을 텐데(예: 한국어·일본어 모두 있는 높임법), LM의 뉴런도 그걸 비슷하게 활성화할까?

## 2.어떻게 보일건데

### 2.0 데이터

UD treebank 43개 언어.

ud에는 크게 단어(word), 원형(lemma), 품사 정보(pos), 형태통사자질(Morphosyntatic features)로 나눠져 있다.

이 실험에서 쓰이는 값은 word, morphosyntatic features, 그리고 pos (POS도 아래 14개 카테고리 중 하나로 프로빙 대상에 포함됨)
빨간색으로 처리된 부분이 Morphosyntatic features

<figure markdown="span"> ![UD treebank 예시: 빨간 동그라미가 morphosyntactic features](post_images/same_neurons_different_languages/ud_example.png){ width="90%" }</figure>
- Number=Plur -> 복수
- Degree=Pos -> 원급
- Definite=Ind|PronType=Art -> 부정 | 관사

ud에서 각 word들을 m-BERT와 XLM-RobERTa를 통해 임베딩
실험에서 사용되는 Morphosyntatic feature들은 unimorph로 변환

이 논문에서 다루는 14개 문법 카테고리:

| 범주                 |                  |
| -------------------- | ---------------- |
| Definiteness         | 한정성           |
| Comparison           | 비교(급)         |
| Possession           | 소유             |
| Aspect               | 상(相)           |
| Polarity             | 극성 (긍정/부정) |
| Number               | 수               |
| Animacy              | 유정성           |
| Mood                 | 서법             |
| Gender               | 성(性)           |
| Person               | 인칭             |
| POS (Part of Speech) | 품사             |
| Case                 | 격               |
| Tense                | 시제             |
| Finiteness           | 정형성           |

### 2.1 큰 와꾸

1. 각 언어-morphosyntatic 카테고리 조합마다, 뉴런들로 문법 자질의 분포를 예측하는 probe 모델을 학습함 (input: 단어 임베딩, output: 문법 자질들의 분포)
   예를들어, 한국어-시제 probe 모델을 학습한다고 하자.
   먹었다라는 단어의 임베딩이 들어가서, [과거: 0.8, 현재: 0.1, 미래: 0.1]가 출력 되는 모델.
2. 학습된 probe로, 문법 자질에 대해 가장 설명력이 높은 top 50개의 뉴런을 뽑음.
3. 언어 쌍 간 그 뉴런들이 겹치는 지 확인
   예를들어, 한국어에서의 높임 뉴런과 일본어에서의 높임 뉴런이 겹치는지

### 2.2. 모델 학습

어떤 dimension이 특정 morphosyntactic feature을 잘 설명 할 수 있을지 찾을거임

조금 더 수학적으로 말하면:
단어 임베딩 h와 특정 뉴런 조합 C가 주어졌을 때, π(morphosyntactic feature 값)를 얼마나 잘 설명(예측)하는 probe($\theta$)를 학습 할거임

$$
p_{\boldsymbol{\theta}}(\pi \mid \boldsymbol{h}) = \sum_{C \subseteq D} p_{\boldsymbol{\theta}}(\pi \mid \boldsymbol{h}, C)\, p(C)
\tag{1}
$$

log-likihood 최대화 되게 $\theta$ 학습

$$
\mathcal{L}(\boldsymbol{\theta}) = \sum_{n=1}^{N} \log \sum_{C \subseteq D} p_{\boldsymbol{\theta}}(\pi^{(n)}, C \mid \boldsymbol{h}^{(n)})
\;\geq\;
\sum_{n=1}^{N} \left( \mathbb{E}_{C \sim q_{\boldsymbol{\phi}}} \left[ \log p_{\boldsymbol{\theta}}(\pi^{(n)}, C \mid \boldsymbol{h}^{(n)}) \right] + \mathrm{H}(q_{\boldsymbol{\phi}}) \right)
\tag{2}
$$

(1)에서 (2) 넘어가는건 자명하다.

### 2.3 top 50 뉴런 뽑기

$\theta$가 학습이 되면, 해당 문법을 가장 잘 설명하는 k개의 dimension을 뽑고 얘를 분석할거임.

- probe는 pθ(π | h, C) 형태 — h(임베딩)를 C가 지정한 차원들만 남기고 나머지는 가려서(masking) 그 부분만으로 π(morphosyntactic feature)를 예측-> 거기서 높은 애들 50개를 뽑는거임.

$$
C_k^{\star} = \operatorname*{argmax}_{\substack{C \subseteq D \\ |C| = k}} \log p_{\boldsymbol{\theta}}(C \mid \mathcal{D})
\tag{3}
$$

### 2.3 결과

#### 카테고리별

<figure markdown="span"> ![Fig 1: 카테고리별 평균 겹침](post_images/same_neurons_different_languages/fig1_category.png){ width="90%" }</figure>

#### 언어쌍 별로

<figure markdown="span"> ![Fig 2: 언어쌍 단위 겹침 heatmap](post_images/same_neurons_different_languages/fig2_language_pair.png){ width="90%" }</figure>

주황색 네모는 유의미하게 겹침을 나타냄.

#### 유의미한 언어쌍 비율

<figure markdown="span"> ![Table 1: 통계적으로 유의미한 언어쌍 비율](post_images/same_neurons_different_languages/table1_significance.png){ width="70%" }</figure>

## 3. 그래서 어떤 요소가 겹침을 크게 만드는데

### 같은 어족

<figure markdown="span"> ![Fig 4: 어족 내/외 겹침 비교](post_images/same_neurons_different_languages/fig4_genus.png){ width="80%" }</figure>

어족이 같으면 더 겹침

- 포인트: 언어
- x축: 같은 어족 겹침
- y축: 다른 어족 겹침

### 모델 크기

<figure markdown="span"> ![Fig 3: 모델 크기에 따른 겹침 비교](post_images/same_neurons_different_languages/fig3_model_size.png){ width="90%" }</figure>
모델이 커질수록 덜 겹침

### 문법자질의 값 개수

<figure markdown="span"> ![Fig 5a: 문법값 개수와 겹침의 상관관계](post_images/same_neurons_different_languages/fig5a_num_values.png){ width="90%" }</figure>
문법 카테고리가 가질 수 있는 값의 종류가 많을수록 겹침이 덜해짐. Person이랑 Number는 예외

### 유형론적 유사도

<figure markdown="span"> ![Fig 5b: 유형론적 유사도와 겹침의 상관관계](post_images/same_neurons_different_languages/fig5b_typology.png){ width="90%" }</figure>
통사 유형이 비슷할수록 겹침이 강해짐
단, animacy는 상관이 제일 강한데, 사실 슬라브어족에만 거의 국한된 카테고리라서.

### 사전학습 데이터 크기

<figure markdown="span"> ![Fig 5c: 사전학습 데이터 크기와 겹침의 상관관계](post_images/same_neurons_different_languages/fig5c_data_size.png){ width="90%" }</figure>

데이터가 많을수록 겹침도 커짐
데이터 많음 → 표현의 질 좋음 → 언어 간 더 얽힘(entangled), 라는 해석.

## 4. 아쉬운 점

핵심 문제: 이 논문의 방법(top-50 뉴런 겹침 측정)은 모델이 **표면적 어휘/서브워드 패턴**을 감지한 것과 **진짜 형태통사 구조**를 학습한 것을 구별하지 못함. 겹침이 크다고 해서 그게 "문법을 이해했다"는 증거가 되는지는 이 실험 설계만으로는 알 수 없음.

- Comparison/Polarity 같은 카테고리는 언어에 따라 별도 단어(영어 more/most, 프랑스어 ne...pas)로도, 접미사(독일어 -er, 라틴어 -ior, 터키어 -me/-ma)로도 실현되는데, 논문은 이 실현 방식 차이를 통제하거나 분석하지 않음.
- 더 결정적으로, 주로 굴절로 실현되는 카테고리들 사이에서도 겹침 정도가 극단적으로 갈림 — Number(대체로 굴절, 겹침 최고 0.74, 비교 쌍 666개)와 Case(대체로 굴절이나 독일어는 관사, 힌디어/우르두어는 후치사에 의존하는 예외가 있음, 겹침 최저 0.10~0.18). 논문은 카테고리별 겹침 편차를 "값 개수"(Fig 5a, 값이 많을수록 겹침이 준다는 음의 상관)로 일부 설명하려 하지만, 정작 Number는 그 상관관계에서도 논문이 직접 명시한 예외임("prominent exceptions being number and person"). 즉 논문 스스로도 이 편차를 완전히 설명하지 못함.
- Comparison(비교 쌍 10개), Polarity(비교 쌍 3개)처럼 표본이 지나치게 작은 카테고리를 다른 카테고리와 동등하게 비교하는 것도 통계적으로 취약함.

**정리**: 이 논문은 "뉴런 겹침 = 범언어적으로 얽힌 문법 표현"이라는 해석을 제시하지만, 그 겹침이 정말 형태통사적 구조를 반영하는지 아니면 서브워드 수준의 표면 패턴 때문인지를 분리해서 검증하지 않음. Number/Case 대조처럼 논문 자체 데이터 안에서도 이 해석과 어긋나는 사례가 있다는 점이 이 논문의 방법론적 공백으로 보임.
