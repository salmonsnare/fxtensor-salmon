# FXTensor

FXTensorは、テンソルベースの計算を行うためのPythonライブラリであり、特に圏論に基づいた確率的なシステムやプロセスのモデル化に適しています。NumPyを活用して効率的な数値計算を実現しています。ラベル付きインデックスを主にサポートしつつ、ラベルなしの数値インデックスも扱える柔軟な設計が特徴です。

## 対象範囲

FXTensor は、有限マルコフ核を NumPy 配列として表します。domain、codomain、任意のラベルと軸の名前を持ちます。対象は合成、テンソル積、複製、破棄、条件付け、ベイズ反転など、圏論的確率論の有限集合上の操作です。連続分布、サンプリングエンジン、このマルコフ核の設定を外れた一般のテンソル代数は対象外です。

## ドキュメント

- [English](https://salmonsnare.github.io/fxtensor-salmon/en/)
- [日本語](https://salmonsnare.github.io/fxtensor-salmon/ja/)
- [変更履歴](CHANGELOG.md)

## 中核となる概念

FXTensorのテンソルは、`profile`（次元情報）と`data`（値）によって定義されます。オプションとして、文字列ラベルを付与することで、テンソルをより直感的で可読性の高いものにできます。

- **プロファイル (Profile)**: `[domain, codomain]` の形式で、入力（domain）と出力（codomain）の次元を指定します。ラベル付きの場合、例えば `[[['a', 'b']], [['x', 'y', 'z']]]` は、2つの入力ラベルと3つの出力ラベルを持つ2x3行列を表します。ラベルなしの場合、`[[2], [3]]` のように数値で次元を指定します。
- **ラベル (Labels, オプション)**: 各次元に文字列ラベルを付与可能で、システムの意味を明確にします。例えば、入力軸に `['a', 'b']`、出力軸に `['x', 'y', 'z']` を設定できます。ラベルなしの場合は、`labels` は `None` になります。
- **名前 (Names, オプション)**: 各軸には、値のラベルとは別に変数名を付けられます。`marginal`、`permute`、`observe` がこの名前を使います。`names=None` のときは、これまでの操作はそのままです。
- **データ (Data)**: テンソルの値を保持するNumPy配列。形状はプロファイルに基づき、domainとcodomainの次元の合計（`len(domain) + len(codomain)`）と一致します。

## 使用例

### 基本的な例：ラベル付きテンソル

```python
import numpy as np
from fxtensor_salmon import FXTensor

# 文字列ラベルを使用して2x3行列を作成
profile = [[['a', 'b']], [['x', 'y', 'z']]]
data = np.array([
    [0.1, 0.2, 0.7],  # a -> x, y, z
    [0.3, 0.3, 0.4]   # b -> x, y, z
])
tensor = FXTensor(profile, data=data)

# ラベルを使用して要素にアクセス
assert tensor.get_label_index(0, 'a') == 0  # 入力軸でラベル 'a' のインデックス
assert tensor.get_index_label(1, 2) == 'z'  # 出力軸でインデックス2のラベル
```

### ラベルなしテンソル

```python
# 数値インデックスを使用して2x3行列を作成
profile = [[2], [3]]
data = np.array([
    [0.1, 0.2, 0.7],
    [0.3, 0.3, 0.4]
])
tensor = FXTensor(profile, data=data)
assert tensor.labels == (None, None)  # ラベルなし
```

### ストランドからテンソルを作成

```python
# ラベル付きストランドからテンソルを作成
profile = [[['a', 'b']], [['x', 'y', 'z']]]
strands = {
    "[[['a']], [['x']]]": 0.1,
    "[[['a']], [['y']]]": 0.2,
    "[[['a']], [['z']]]": 0.7,
    "[[['b']], [['x']]]": 0.3,
    "[[['b']], [['y']]]": 0.3,
    "[[['b']], [['z']]]": 0.4
}
tensor = FXTensor.from_strands(profile, strands)
assert tensor.labels == ([['a', 'b']], [['x', 'y', 'z']])
```

### ラベル付きテンソルの合成

```python
# P(Y|X) ここで X={a,b}, Y={x,y}
tensor1 = FXTensor(
    [[['a', 'b']], [['x', 'y']]],
    data=np.array([
        [0.2, 0.8],  # a -> x, y
        [0.6, 0.4]   # b -> x, y
    ])
)

# P(Z|Y) ここで Y={x,y}, Z={p,q}
tensor2 = FXTensor(
    [[['x', 'y']], [['p', 'q']]],
    data=np.array([
        [0.3, 0.7],  # x -> p, q
        [0.9, 0.1]   # y -> p, q
    ])
)

# 合成: P(Z|X) = P(Y|X) ; P(Z|Y)
result = tensor1.composition(tensor2)
assert result.labels == ([['a', 'b']], [['p', 'q']])
assert np.allclose(result.data, [
    [0.2*0.3 + 0.8*0.9, 0.2*0.7 + 0.8*0.1],  # a -> p, q
    [0.6*0.3 + 0.4*0.9, 0.6*0.7 + 0.4*0.1],  # b -> p, q
])
```

### ラベル付きテンソル積

```python
# P(X) ここで X={a,b}
tensor1 = FXTensor(
    [[], [['a', 'b']]],
    data=np.array([0.3, 0.7])
)

# P(Y) ここで Y={x,y,z}
tensor2 = FXTensor(
    [[], [['x', 'y', 'z']]],
    data=np.array([0.2, 0.3, 0.5])
)

# テンソル積: P(X,Y) = P(X) ⊗ P(Y)
result = tensor1.tensor_product(tensor2)
assert result.labels == (None, [['a', 'b'], ['x', 'y', 'z']])
assert np.allclose(result.data, np.outer(
    np.array([0.3, 0.7]),
    np.array([0.2, 0.3, 0.5]),
))
```

## 単純な例：天気予報（ラベル付き）

天候が「晴れ」または「雨」のシステムをモデル化します。

- **状態テンソル**: 現在の天気の確率をラベル付きで表現。今日が晴れなら、状態は `[1, 0]`。

  ```python
  weather_states = ['晴れ', '雨']
  sunny_today = FXTensor([[], [weather_states]], data=np.array([1, 0]))
  ```

- **プロセス・テンソル**: 天気予報をラベル付きのマルコフ核として表現。

  ```python
  forecast_matrix = np.array([
      [0.8, 0.2],  # 晴れ -> 晴れ: 0.8, 雨: 0.2
      [0.4, 0.6]   # 雨 -> 晴れ: 0.4, 雨: 0.6
  ])
  forecast_tensor = FXTensor([[weather_states], [weather_states]], data=forecast_matrix)
  ```

- **合成**: 今日の状態と予報を合成し、明日の天気を予測。

  ```python
  sunny_tomorrow = sunny_today.composition(forecast_tensor)
  sunny_idx = sunny_tomorrow.get_label_index(0, '晴れ')
  p_sunny = sunny_tomorrow.data[sunny_idx]  # 0.8
  ```

### 条件付き独立性：天気、傘、予報

予報は、出かける先の天気と、傘を持っていくかどうかの両方を決めます。予報を条件にすれば、天気と傘は条件付き独立です。天気と傘だけの周辺では、両者はまだ連動します。

API の同時分布の順は、天気 ⊗ 傘 ⊗ 予報（`X ⊗ Y ⊗ Z` で、`Z` が最後）です。図は同じ変数を `X ⊗ Z ⊗ Y` の順に描き、下から上に読みます。左は `X ⊥ Y | Z` の copy–discard 等式、右は `conditional_product` の構成 `p_Z ; copy_Z ; (p(x|z) ⊗ id_Z ⊗ q(y|z))`、下は `Z` が自明なときの周辺の積です。

<img src="docs/_static/figures/conditional_independence.svg" alt="条件付き独立性 X ⊥ Y | Z と conditional_product">

```python
forecast = ['晴れ', '雨']
weather = ['乾燥', '湿潤']
umbrella = ['置いていく', '持っていく']
p_wf = FXTensor([[], [weather, forecast]], data=np.array([
    [0.45, 0.05],  # 乾燥
    [0.05, 0.45],  # 湿潤
]))
p_uf = FXTensor([[], [umbrella, forecast]], data=np.array([
    [0.40, 0.10],  # 置いていく
    [0.10, 0.40],  # 持っていく
]))
joint = FXTensor.conditional_product(p_wf, p_uf, 2)
assert joint.labels == (None, [weather, umbrella, forecast])
assert joint.is_conditionally_independent(2, 3)
weather_umbrella = joint.marginalization(3)
assert not weather_umbrella.is_independent(2)
```

### 交換可能性：バイアスが未知のコイン

コインのバイアスに事前分布を置くと、投げた結果の列は交換可能です。その事前分布が一点に集中していなければ、投げは独立ではありません。

状態 `p: I → X^{⊗n}` が位置 `k`（1 始まり）で交換可能とは、`k` 番目と `(k+1)` 番目の紐を入れ替えても変わらないことです。`p ; (id^{⊗(k-1)} ⊗ swap(X,X) ⊗ id^{⊗(n-k-1)}) = p` で、`(k-1) + 2 + (n-k-1) = n` です。列 `p_n: I → X^{⊗n}` が Kolmogorov 整合的とは、`n` 番目の紐を破棄すると `p_{n-1}` に戻ることです。`p_n ; (id^{⊗(n-1)} ⊗ !) = p_{n-1}`。

<img src="docs/_static/figures/exchangeability.svg" alt="p ; (id^{⊗(k-1)} ⊗ swap(X,X) ⊗ id^{⊗(n-k-1)}) = p">

<img src="docs/_static/figures/kolmogorov_consistency.svg" alt="p_n ; (id^{⊗(n-1)} ⊗ !) = p_{n-1}">

```python
bias = ["公平", "表に偏る"]
side = ["表", "裏"]
prior = FXTensor([[], [bias]], data=np.array([0.5, 0.5]))
kernel = FXTensor(
    [[bias], [side]],
    data=np.array([
        [0.5, 0.5],  # 公平
        [0.9, 0.1],  # 表に偏る
    ]),
)
flips = FXTensor.mixture_of_iid(prior, kernel, 3)
assert flips.labels == (None, [side, side, side])
assert flips.is_exchangeable()
sequence = [FXTensor.mixture_of_iid(prior, kernel, n) for n in range(1, 5)]
assert FXTensor.is_kolmogorov_consistent(sequence)
pair = flips.marginalization(3)
assert not pair.is_independent(2)

point = FXTensor([[], [bias]], data=np.array([0.0, 1.0]))
fixed = FXTensor.mixture_of_iid(point, kernel, 3)
assert fixed.is_independent(2)
```

### 名前付きの軸：周辺化と観測

ラベルは紐の上の点の名前（`低`、`高`）です。名前は紐そのものの名前（`A`、`C`、`D`）なので、同じラベルの紐でも区別できます。状態 `p: I → A ⊗ B ⊗ C` で `B` だけを残すのは、配線 `p ; (! ⊗ id_B ⊗ !) = p_B` です。紐の並べ替えは置換です。

<img src="docs/_static/figures/named_marginal.svg" alt="p ; (! ⊗ id_B ⊗ !) = p_B">

<img src="docs/_static/figures/named_permute.svg" alt="p ; sigma_{C,A,B} = p'">

```python
level = ["低", "高"]
prior_data = np.array([0.25, 0.75])
given_a = np.array([
    [0.8, 0.2],  # A = 低
    [0.4, 0.6],  # A = 高
])
given_c = np.array([
    [0.9, 0.1],  # C = 低
    [0.3, 0.7],  # C = 高
])
joint = FXTensor(
    [[], [level, level, level]],
    data=prior_data[:, None, None] * given_a[:, :, None] * given_c[None, :, :],
    names=([], ["A", "C", "D"]),
)
post, evidence = joint.observe(C="高")
assert post.names == (None, ["A", "D"])
prior = FXTensor([[], [level]], data=prior_data, names=([], ["A"]))
kernel = FXTensor([[level], [level]], data=given_a, names=(["A"], ["C"]))
inversion = kernel.bayesian_inversion(prior)
assert np.allclose(post.marginal("A").data, inversion.data[1])
assert np.isclose(evidence, joint.marginal("C").data[1])
```

## 発展的な例：多次元システム（ラベル付き）

**場所**（市街地、田舎）を条件とする **季節**（春、夏、その他）と **天気**（晴れ、雨）をモデル化します。

`conditionalization` と `jointification` は **状態（空の domain）専用** です。`marginalization` は核にも使えます。

### 核: P(季節, 天気 | 場所)

プロファイル `[[['市街地', '田舎']], [['春', '夏', 'その他'], ['晴れ', '雨']]]`、データの形状は `(2, 3, 2)`。各場所のブロックの和は 1 です。

```python
location_labels = ['市街地', '田舎']
season_labels = ['春', '夏', 'その他']
weather_labels = ['晴れ', '雨']
process_data = np.array([
    [[0.2, 0.1], [0.3, 0.1], [0.2, 0.1]],  # 市街地
    [[0.1, 0.2], [0.2, 0.2], [0.1, 0.2]],  # 田舎
])
process_tensor = FXTensor(
    [[location_labels], [season_labels, weather_labels]],
    data=process_data,
)

# 天気を周辺化して P(季節 | 場所)
season_tensor = process_tensor.marginalization(start_B=2)
assert season_tensor.labels == ([['市街地', '田舎']], [['春', '夏', 'その他']])
assert np.allclose(season_tensor.data, [
    [0.3, 0.4, 0.3],
    [0.3, 0.4, 0.3],
])
```

### 同時状態: P(場所, 季節, 天気)

状態は domain が空です。最後の軸を `conditionalization(3)` で割ると `P(天気 | 場所, 季節)` になります。

```python
joint_data = np.array([
    [[0.08, 0.04], [0.12, 0.04], [0.08, 0.04]],  # 市街地、合計 0.4
    [[0.06, 0.12], [0.12, 0.12], [0.06, 0.12]],  # 田舎、合計 0.6
])
joint = FXTensor(
    [[], [location_labels, season_labels, weather_labels]],
    data=joint_data,
)

cond_tensor = joint.conditionalization(concat_start_index=3)
assert cond_tensor.labels == (
    [['市街地', '田舎'], ['春', '夏', 'その他']],
    [['晴れ', '雨']],
)
assert cond_tensor.is_markov()
assert np.allclose(cond_tensor.data, [
    [[2/3, 1/3], [0.75, 0.25], [2/3, 1/3]],
    [[1/3, 2/3], [0.50, 0.50], [1/3, 2/3]],
])
```

### 2つの状態の同時化

引数はどちらも状態である必要があります。空の domain のラベルは `None` になります。

```python
location_state = FXTensor([[], [location_labels]], data=np.array([0.6, 0.4]))
traffic_labels = ['少ない', '多い']
traffic_state = FXTensor([[], [traffic_labels]], data=np.array([0.7, 0.3]))
joint_state = location_state.jointification(traffic_state)
assert joint_state.labels == (None, [['市街地', '田舎'], ['少ない', '多い']])
assert np.allclose(joint_state.data, [
    [0.42, 0.18],
    [0.28, 0.12],
])
```

### Key Method Applications

#### `from_json(json_data)`

JSONデータからテンソルを作成します。プロファイルとデータをJSON形式で読み込み、FXTensorインスタンスを返します。

```python
json_data = {
    "profile": [[['a', 'b']], [['x', 'y']]],
    "data": [[0.2, 0.8], [0.6, 0.4]]
}
tensor = FXTensor.from_json(json_data)
assert tensor.labels == ([['a', 'b']], [['x', 'y']])
```

#### `from_strands(profile, strands)`

ストランド（文字列表現のスパースデータ）からテンソルを作成します。非ゼロ要素を効率的に指定可能。

```python
profile = [[['a', 'b']], [['x', 'y', 'z']]]
strands = {
    "[[['a']], [['x']]]": 0.1,
    "[[['a']], [['y']]]": 0.2,
    "[[['a']], [['z']]]": 0.7,
    "[[['b']], [['x']]]": 0.3,
    "[[['b']], [['y']]]": 0.3,
    "[[['b']], [['z']]]": 0.4
}
tensor = FXTensor.from_strands(profile, strands)
assert tensor.labels == ([['a', 'b']], [['x', 'y', 'z']])
```

#### `identity_tensor(list_x)`

指定された次元に対する単位テンソル（アイデンティティ）を作成します。ラベル付きまたは数値次元に対応。

```python
labels = [['a', 'b']]
id_tensor = FXTensor.identity_tensor(labels)
assert id_tensor.labels == ([['a', 'b']], [['a', 'b']])
```

#### `copy_tensor(list_x, n=2)`

対角コピー射 `X → X^{⊗ n}` を作成します。`n=0` は破棄、`n=1` は恒等です。

```python
copy = FXTensor.copy_tensor([2])
assert copy.profile == [[2], [2, 2]]
assert np.array_equal(copy.data, [
    [[1, 0],
     [0, 0]],
    [[0, 0],
     [0, 1]],
])

labeled_copy = FXTensor.copy_tensor([['a', 'b']])
assert labeled_copy.labels == ([['a', 'b']], [['a', 'b'], ['a', 'b']])
```

#### `unit_tensor(dims)`

指定された次元に対する単位状態テンソル（すべて1のベクトル）を作成します。

```python
dims = [2, 3]
unit = FXTensor.unit_tensor(dims)
assert unit.profile == [[], dims]
assert np.all(unit.data == 1)
```

#### `delta_tensor(dims)`

指定された次元に対するデルタテンソル（アイデンティティ行列）を作成します。複製操作に使用。

```python
dims = [2]
delta = FXTensor.delta_tensor(dims)
assert delta.profile == [[dims], [dims]]
```

## DisCoPy 連携

`fxtensor-salmon` はラベル付きテンソルを [DisCoPy](https://discopy.org) の `Tensor` / `Box` に変換し、`discopy.markov` の図式（Copy / Discard / Swap / Id）を `FXTensor` として解釈できます。この追加機能は Python 3.10 以上が必要で、次で入ります。

```shell
pip install fxtensor-salmon[discopy]
```

プロファイルの各因子が1本のワイヤです。ラベルなしは `Dim` に対応し、ラベルはマルコフ型の名前に載せて `Box` から戻すときに復元します。

```python
from discopy.markov import Copy, Discard, Id, Swap, Ty
from fxtensor_salmon import FXTensor
from fxtensor_salmon.discopy import FXTensorFunctor, from_tensor, to_box, to_tensor

kernel = FXTensor(
    [[2], [2]],
    data=np.array([[0.8, 0.2], [0.4, 0.6]]),
)
assert from_tensor(to_tensor(kernel)) == kernel

weather = ['Sunny', 'Rainy']
forecast = FXTensor([[weather], [weather]], data=np.array([[0.8, 0.2], [0.4, 0.6]]))
box = to_box(forecast, name="forecast")

x, y = Ty('x'), Ty('y')
F = FXTensorFunctor({x: 2, y: 3}, {})
assert F(Copy(x)) == FXTensor.copy_tensor([2])
assert F(Discard(x)) == FXTensor.exclamation([2])
assert F(Swap(x, y)) == FXTensor.swap([2], [3])
assert F(Id(x)) == FXTensor.identity_tensor([2])
```

## 理論的背景：マルコフ圏との関係

`fxtensor-salmon` は、圏論的確率論の **マルコフ圏** に基づいて設計されています。マルコフ圏は確率的なシステムを抽象的に扱う数学的構造です。

### マルコフ圏の基本要素

- **対象**: 状態空間。`FXTensor` では、`profile` の `domain` や `codomain`（例: `[['市街地', '田舎']]` や `[[2]]`）で表現。
- **射**: マルコフ核（確率的な遷移）。`FXTensor` のインスタンスは、プロファイルとデータで射を表現。

### ストリング図

図は上から下へ読みます（入力が上、出力が下）。描き方は T. Fritz（arXiv:1908.07021）の図を参考にした独自の TikZ 実装です。箱は射、三角形は状態 `I → X`、黒丸から下へ2本に分かれるのが `copy`、黒丸で終わる紐が discard `!` です。ソースは [`docs/diagrams/`](docs/diagrams/) にあります。

copy は余結合的・余単位的・余可換です:

<img src="docs/diagrams/copy_associativity.svg" alt="余結合律">

<img src="docs/diagrams/copy_counitality.svg" alt="余単位律">

<img src="docs/diagrams/copy_commutativity.svg" alt="余可換律">

すべての射はマルコフ的（discard が自然）で `f ; ! = !` が成り立ちます。`FXTensor` では核の各行の和が 1 であることに対応します:

<img src="docs/diagrams/discard_naturality.svg" alt="f ; ! = !">

### マルコフ圏の操作

| メソッド | 役割 | いつ使うか |
|---|---|---|
| `composition` | 逐次合成 `A→B` のあと `B→C` | プロセスを直列につなぐ。状態に核を適用する |
| `tensor_product` | モノイド積 | 独立な系を並列に置く |
| `marginalization` | 出力の接尾を破棄 | 不要な出力軸を和で落とす |
| `marginal` | 名前を付けた codomain の紐だけ残す | 真ん中の紐も含めて、残りを和で落とす |
| `marginalize` | 名前を付けた codomain の紐を落とす | 落とす紐を指定する。残りは元の順 |
| `permute` | codomain の紐を名前の順に並べ替える | 配線核を自作せずに紐を移す |
| `observe` | 状態を `名前=ラベル` で条件付ける | 事後の同時状態と証拠の確率を返す |
| `conditionalization` | 同時状態 → 核 | 同時分布を条件付きに割る（状態専用） |
| `partial_composition` | 一部のワイヤーだけ合成 | 出力の接頭は残し、接尾だけ次の核へつなぐ |
| `jointification` | 2つの状態の同時化 | 独立な2つの状態から同時状態を作る（状態専用） |
| `conditional` | 核 `A → X ⊗ Y` → `A ⊗ X → Y` | domain 付きの核を条件付きに割る（`conditionalization` の一般化） |
| `is_conditionally_independent` | 余域 `X ⊗ Y ⊗ Z` で `Z` を与えた `X ⊥ Y` | 状態または核を copy–discard 等式で判定する |
| `conditional_product` | `X ⊗ Z` と `Y ⊗ Z` の同時分布から `X ⊗ Y ⊗ Z` を作る | 条件付き独立な同時分布を作る（状態、または domain を共有する核） |
| `is_independent` | `Z` が空のときの `X ⊥ Y` | 条件付き独立性の特別な場合 |
| `is_exchangeable` | `I → X^{⊗n}` が隣接する swap で不変か | `k` 番目と `(k+1)` 番目の因子を入れ替えても状態が変わらないかを調べる |
| `symmetrize` | 因子のあらゆる置換で平均する | 同時状態を交換可能な状態にする |
| `is_kolmogorov_consistent` | `p_n ; (id^{⊗(n-1)} ⊗ !) = p_{n-1}` | `n` 番目の紐を破棄すると一つ前の状態に戻るかを調べる |
| `iid` | `p ⊗ … ⊗ p` | i.i.d. な状態または核を作る |
| `mixture_of_iid` | `prior ; copy_Θ^{(n)} ; kernel^{⊗n}` | i.i.d. 列の混合を作る（交換可能。独立なのは Dirac 事前分布のときだけ） |
| `bayesian_inversion` | `f: X → Y` と事前分布 `I → X` → `f†: Y → X` | ベイズ更新・事後分布の核を作る |
| `almost_surely_equal` | `f = g`（p-ほとんど確実に） | 事前分布が質量を持つ点だけで核を比較する |
| `is_absolutely_continuous` | `p ≪ q` | 状態・核の台の包含を確認する |
| `exclamation` | 破棄射 `X → I` | すべて1の破棄テンソルを作る |
| `copy_tensor` | 複製射 `X → X^{⊗ n}` | 決定性のコピー / 対角（`n=0` は破棄） |
| `delta_tensor` | 恒等（`identity_tensor` の別名） | 恒等核を作る |

#### `composition` — 直列の接続

`f` の codomain と `g` の domain が一致するときに使います。数値は上のラベル付き例と同じで、`P(Z|X) = P(Y|X) ; P(Z|Y)` です。

```python
result = tensor1.composition(tensor2)
assert np.allclose(result.data, [[0.78, 0.22], [0.54, 0.46]])
```

<img src="docs/diagrams/composition.svg" alt="f ; g">

#### `tensor_product` — 独立な系の並列

<img src="docs/diagrams/tensor_product.svg" alt="f ⊗ g">

2つの射（または2つの状態）を結合せずに並べるときに使います。

```python
px = FXTensor([[], [['a', 'b']]], data=np.array([0.3, 0.7]))
py = FXTensor([[], [['x', 'y', 'z']]], data=np.array([0.2, 0.3, 0.5]))
pxy = px.tensor_product(py)
assert pxy.labels == (None, [['a', 'b'], ['x', 'y', 'z']])
assert np.allclose(pxy.data, [[0.06, 0.09, 0.15], [0.14, 0.21, 0.35]])
```

#### `marginalization` — 出力の接尾を落とす

`start_B`（1始まり）は、和をとって捨てる codomain 軸の先頭です。状態 `[[], [2, 3]]` で `start_B=2` なら先頭軸だけ残ります。

```python
state = FXTensor([[], [2, 3]], data=np.array([
    [0.1, 0.2, 0.3],
    [0.15, 0.05, 0.2],
]))
marginal = state.marginalization(2)
assert marginal.profile == [[], [2]]
assert np.allclose(marginal.data, [0.6, 0.4])
```

#### `conditionalization` — 同時状態から核へ

状態にだけ使えます。`concat_start_index`（1始まり）は新しい codomain の先頭軸です。和が0のスライスは0のままです。

```python
joint_state = FXTensor([[], [2, 2]], data=np.array([[0.1, 0.2], [0.0, 0.0]]))
kernel = joint_state.conditionalization(2)
assert kernel.profile == [[2], [2]]
assert kernel.is_markov()
assert np.allclose(kernel.data, [[1/3, 2/3], [0.0, 0.0]])
```

#### `partial_composition` — 末尾の出力だけ合成

`f: A → B ⊗ C` と `g: C → D` に対し、`f.partial_composition(g, 2)` は `B` を残して `C` だけ合成し、`A → B ⊗ D` を返します。

```python
f = FXTensor([[2], [2, 2]], data=np.array([
    [[1.0, 0.0], [0.0, 1.0]],
    [[0.0, 1.0], [1.0, 0.0]],
]))
g = FXTensor([[2], [2]], data=np.array([
    [0.2, 0.8],
    [0.6, 0.4],
]))
partial = f.partial_composition(g, 2)
assert partial.profile == [[2], [2, 2]]
assert np.allclose(partial.data, [
    [[0.2, 0.8], [0.6, 0.4]],
    [[0.6, 0.4], [0.2, 0.8]],
])
```

`concat_start_index=1` は codomain 全体との合成です（テストがカバーしている場合）。

#### `jointification` — 2つの状態を同時化

状態同士のテンソル積と同じ数値になります。どちらも domain が空である必要があります。

```python
px = FXTensor([[], [['a', 'b']]], data=np.array([0.3, 0.7]))
py = FXTensor([[], [['x', 'y', 'z']]], data=np.array([0.2, 0.3, 0.5]))
joint_xy = px.jointification(py)
assert joint_xy.labels == (None, [['a', 'b'], ['x', 'y', 'z']])
assert np.allclose(joint_xy.data, [[0.06, 0.09, 0.15], [0.14, 0.21, 0.35]])
```

#### `bayesian_inversion` — 事後分布の核

<img src="docs/diagrams/bayesian_inversion.svg" alt="p;copy;(id⊗f) = p;f;copy;(f†⊗id)">

事前分布 `p: I → X` と核 `f: X → Y` に対し、`f.bayesian_inversion(p)` は `f†(x|y) = p(x) f(y|x) / Σ p(x') f(y|x')` となる `f†: Y → X` を返します（Cho & Jacobs）。`p ; copy ; (id ⊗ f) = p ; f ; copy ; (f† ⊗ id)` を満たします。証拠が0の出力はゼロのままです。

```python
health = ['Sick', 'Healthy']
result = ['Positive', 'Negative']
prior = FXTensor([[], [health]], data=np.array([0.01, 0.99]))
test = FXTensor([[health], [result]], data=np.array([[0.9, 0.1], [0.05, 0.95]]))
posterior = test.bayesian_inversion(prior)
assert posterior.labels == ([result], [health])
assert np.isclose(posterior.data[0, 0], 2 / 13)  # P(Sick | Positive)
```

#### `conditional` — 核の条件付け

`f.conditional(k)` は `f: A → X ⊗ Y` を `A ⊗ X → Y` にします。`k`（1始まり）は `Y` の最初の codomain 軸です。状態に対しては `conditionalization(k)` と一致します。

```python
f = FXTensor([[['a']], [['x0', 'x1'], ['y0', 'y1']]], data=np.array([[[0.1, 0.3], [0.2, 0.4]]]))
c = f.conditional(2)
assert c.labels == ([['a'], ['x0', 'x1']], [['y0', 'y1']])
assert np.allclose(c.data, [[[0.25, 0.75], [1/3, 2/3]]])
```

#### `support`・`almost_surely_equal`・`is_absolutely_continuous` — ほとんど確実な推論

<img src="docs/diagrams/almost_surely_equal.svg" alt="p;copy;(id⊗f) = p;copy;(id⊗g)">

`support()` は非ゼロ成分の 0/1 指示テンソルを返します（profile とラベルはそのまま）。`f.almost_surely_equal(g, p)` は Fritz の `p ; copy ; (id ⊗ f) = p ; copy ; (id ⊗ g)`、つまり `p` の台の上で `f` と `g` が一致するかを判定します。`p.is_absolutely_continuous(q)` は `p ≪ q`（`q` が0なら `p` も0。核では入力ごと。arXiv:2308.00651 参照）を判定します。ゼロ判定は `_ATOL` を使い、ラベルは比較しません。

```python
prior = FXTensor([[], [['x0', 'x1', 'x2']]], data=np.array([0.4, 0.6, 0.0]))
f = FXTensor([[['x0', 'x1', 'x2']], [['y0', 'y1']]], data=np.array([[0.2, 0.8], [0.5, 0.5], [1.0, 0.0]]))
g = FXTensor([[['x0', 'x1', 'x2']], [['y0', 'y1']]], data=np.array([[0.2, 0.8], [0.5, 0.5], [0.3, 0.7]]))
assert np.array_equal(prior.support().data, [1.0, 1.0, 0.0])
assert f.almost_surely_equal(g, prior)   # f と g は確率0の点 x2 でのみ異なる
assert f.is_absolutely_continuous(g)     # すべての x で f(·|x) ≪ g(·|x)
assert not g.is_absolutely_continuous(f)
```

### 確率的性質

- `is_markov()`: 出力の合計が1（または0）か検証。状態（domain が空）は常に `False` を返します。状態の正規化は `np.isclose(state.data.sum(), 1)` で確認してください。
- `is_deterministic()`: すべての codomain スライスが点質量（one-hot）なら True。`f ; copy = copy ; (f ⊗ f)` と同値。ゼロのスライスは決定的とみなしません。
- ラベル付きテンソルでは、`get_label_index` と `get_index_label` で確率分布の意味を直感的に解釈可能。

## テスト

テストは `pytest` を使用し、`tests/test_fxtensor.py` に実装されています。

```bash
pytest
```

## 貢献・コミュニティ・セキュリティ・サポート

上の対象範囲に合う貢献を歓迎します。開発環境、テスト、プルリクエストの手順は [CONTRIBUTING.md](CONTRIBUTING.md) を見てください。

- コミュニティの規範: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- セキュリティ報告: [SECURITY.md](SECURITY.md)（公開 Issue には書かないでください）
- 質問、バグ、機能要望: [SUPPORT.md](SUPPORT.md)

このプロジェクトはボランティアの単独メンテナが維持しています。公開 Issue への最初の返信は、通常 14 日以内です。

## 参考文献
- [1] [檜山正幸のキマイラ飼育記 (はてなBlog), マルコフ圏 A First Look -- 圏論的確率論の最良の定式化](https://m-hiyama.hatenablog.com/entry/2020/06/09/154044)
- [2] [檜山正幸のキマイラ飼育記 (はてなBlog), マルコフ圏におけるテンソル計算の手順とコツ](https://m-hiyama.hatenablog.com/entry/2021/04/05/153325)
- [3] [K. Cho and B. Jacobs, Disintegration and Bayesian Inversion via String Diagrams (arXiv:1709.00322)](https://arxiv.org/abs/1709.00322)
- [4] [T. Fritz, A synthetic approach to Markov kernels, conditional independence and theorems on sufficient statistics (arXiv:1908.07021)](https://arxiv.org/abs/1908.07021)
- [5] [T. Fritz, T. Gonda, A. Lorenzin, P. Perrone, D. Stein, Absolute continuity, supports and idempotent splitting in categorical probability (arXiv:2308.00651)](https://arxiv.org/abs/2308.00651)
- [6] [T. Fritz, T. Gonda, P. Perrone, De Finetti's theorem in categorical probability (arXiv:2105.02639)](https://arxiv.org/abs/2105.02639)
- [7] [F. Vaccarino, Statistical models as natural transformations (arXiv:2609.22929)](https://arxiv.org/abs/2609.22929)
