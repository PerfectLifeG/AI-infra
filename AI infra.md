# Attention
## FullAttention
![[Data/Assets/8bf8b3b49bf34b13695fecdf4862e3ad_MD5.webp|405]]

## LinearAttention
![[Data/Assets/eeff18d3c888ca2c0b05024ae3033412_MD5.webp|412]]

线性：每个token的K和V累加到一个固定大小的汇总里，再用每个token的Q去读取它。只要模型维度固定，**每个token贡献一次、读取一次**

**insight：**
**注意力需要一种由查询决定的<mark style="background:rgba(3, 135, 102, 0.2)">加权读取</mark>方式，相似度函数可以设计**
**即：给定当前查询 $q$，历史上每个 $v_i$ 应该占多大权重？**
 $$o(q)= \frac{\sum_i \mathrm{sim}(q,k_i)\,v_i} {\sum_i \mathrm{sim}(q,k_i)}$$
$\mathrm{sim}(q,k)$
Softmax Attention：  $exp(q^\top k/\sqrt{d_k})$
Linear Attention： $\phi(q)^\top\phi(k)$

**为什么用点积？**  可以维护一个Cache加速计算
令 $a=\phi(q)$、$b_i=\phi(k_i)$
$$\underbrace{(b_i^\top a)\,v_i}_{\text{先用查询给这个 token 打分，再乘它的值}} \;=\; \underbrace{(v_i b_i^\top)\,a}_{\text{先把这个 token 的键和值结合，再代入查询}}$$
所以只需维护
$$ M_t=\sum_{i\le t}v_i b_i^\top,\qquad z_t=\sum_{i\le t}b_i\qquad \\\\o_t=\frac{M_t a_t}{z_t^\top a_t} $$
即每次计算：
$$ M_{\text{t}}=M_{\text{t-1}}+vb^\top,\qquad z_{\text{t}}=z_{\text{t-1}}+b $$$$ o=\frac{M_{\text{t}}a}{z_{\text{t}}^\top a} $$

## PagedAttention




## RadixAttention




## FlashAttention

注意力得分表非常占显存，并且朴素实现还会反复搬运这张表：先把算好的分数写进 GPU 的大容量显存（HBM），再读出来做 softmax，把权重写回去，最后又读出来乘 V
为什么要搬来搬去，而不直接继续计算？
因为GPU的高速缓存存不下，所以只能一次取一部分

这就是online softmax

WQ


## PAT


# KV Cache
![[Data/Assets/3be2c6b519effb3088267c21f019b355_MD5.webp]]
## Full Attention


## MQA/GQA
共用KV
由于Q不一样，算出来的不一样

## MLA
压缩KV，投影回来的KV不一样

## DSA
indexer：什么样的Q和什么样的K更匹配


## SWA


## CSA


## Gated Attention


## Linear Attention


## Mamba




# 推理引擎框架
## SGLang


### Radix tree
是节省空间的Trie





## vLLM





## Jamba
![[Data/Assets/34ed5975dbd1aec8d02108d5b1ac023f_MD5.webp]]



## Mooncake




## HiCache






# **Cache管理**
**如果 KV 池满了，Mamba 池却还有空槽，KV 能用上这部分显存吗？**




## Marconi \[MLSys 2025]
### 动机
混合架构大模型的推理缓存，即使共享前1000个Token，但是由于$S_{1000}$可能没有保存，只存了$S_{800}$，则800-1000需要重新计算。
![[Data/Assets/eb297fa858bd0c430e9d369543e238ac_MD5.webp]]
为什么不像KV一样保存全部状态点呢？


### insight
**Marconi 考虑命中一次能省多少计算**

### Cache Admission
使用Radix Tree记录请求的 token 序列，第二个请求到达后，在其 **Prefill 之前**，先试着把它插入树中，在前缀树里比较 token 序列，看看会在哪里产生新的分叉，如果已有可用的 \(S_{800}\) 和配套的 KV，B 就从第 801 个 token 开始跑模型。

1. **请求 A 建立路径。** 系统处理文档和问题 A。此时文档末尾还没有显现为分叉点，所以这一规则不会专门在第 1,000 个 token 建立检查点。
2. **请求 B 发现分叉。** **试探性插入**识别出共享文档。假设最近可用的检查点仍在第 800 个 token，B 就从那里继续计算，并在处理完第 1,000 个 token 时保存新状态$S_{1000}$。
3. **请求 C 用上检查点。** 如果对应的 Attention KV 和 $S_{1000}$ 都还在缓存里，C 就能跳过整份文档，从自己的问题开始处理。

**所以纯输入前缀通常从第三次出现才开始受益，即$S_{1000}$能直接用了**

而对于多轮对话，在上一轮**结束解码时**直接保存状态。

**传统做法：**
模型在 Prefill 时每 32 个 token 分成一组（chunk），并在组与组之间传递循环状态
第 80 个 token 在第三组中间。要从第 81 个直接接着算，就需要 $S_{80}$。低开销的做法是**直接保存分组计算已经产生的 $S_{64}$**，省去单独提取 $S_{80}$ 的开销
这里的“低开销”说的是**建立检查点时**省事。代价是**下次复用时**，即使两个请求共享前 80 个 token，也得从第 65 个开始算


### Cache Eviction（FLOP-aware 驱逐算法）
假如显存只够留一个检查点，一个刚被访问过，另一个每次命中都能省下更多计算，Marconi 怎么选？
**显存满了，应该先淘汰哪个前缀？**

1. **FLOP-efficiency**
LRU（最近最少使用）会优先淘汰最久没被访问的缓存项。这个规则用访问时间估计下一次命中的可能性。
Marconi：命中一次，能省下多少计算？**即衡量省下的计算量和占用的空间**
$$ \text{FLOP efficiency} = \frac{\text{命中时可省下的浮点运算量}} {\text{缓存状态占用的字节数}} $$
分子包括跳过的 Attention、SSM 和 MLP 计算，分母包括需要存下来的 Attention KV 和 SSM 状态。
**MLP 也算进分子**，因为命中后可以跳过这段前缀在 MLP 层的计算，即使系统没有为它单独保存状态。
举例：

Q：最后一个MLP后续没有保存checkpoint？
最后一个 MLP 的输出走的是另一条路：它经过模型的输出头（LM Head），用来预测下一个 token。

假设输入 `A B D`，假设 `A B` 的 Attention KV 和 SSM 检查点都命中了
则模型直接处理 `D`。它会读取 `A B` 的 KV 和 SSM 状态，跑完 `D` 自己的最后一个 MLP，再用 `D` 的输出预测下一个 token。`B` 的最后一个 MLP 原本是用来预测 `B` 后面是什么，而这里 `D` 已经给定了。

B的最终表示：模型的最后一层，**输出头的输入**
B的预测分数：logits，**输出头的输出**

但如果下次输入只有 `A B`，让模型续写，系统要的就是 **`B` 后面**的分数。由于这份分数和 `B` 的最终表示都没留在缓存里，系统就得从能恢复的位置重新算到 `B`。


在 Radix Tree 中，子节点的计算收益按**相对于父节点多省了多少**来计算，这样共享前缀的收益就不会重复计入。


2. **FLOP-aware 打分**
Marconi 把所有缓存候选项的访问新近度（recency）和 FLOP efficiency 分别归一化到 0 到 1，再给每个节点打分。空间不足时，反复淘汰最低分的节点，直到腾出足够空间。

$$ S(n)=\operatorname{recency}(n)+\alpha\cdot\operatorname{flop\_efficiency}(n) $$
$$ \boxed{ \mathrm{recency}(n)=\frac{r_n-r_{\min}}{r_{\max}-r_{\min}}, \qquad r_n=\frac{1}{t_{\mathrm{now}}-t_{\mathrm{last}}(n)} } $$
3. $\alpha$ 由请求负载决定
Marconi 启动时先用 LRU，第一次淘汰后收集一段请求样本，再用这些请求回放不同的 $\alpha$，选出**令 token 命中率最高**的值。

**1. 刚启动，先设 $\alpha=0$**，**一旦需要腾空间，就按 LRU 淘汰**
**2. 第一次需要腾空间，开始收集样本**
假设服务已经看到了 20 条请求，这时第一次出现缓存空间不够。Marconi 按 LRU 完成这次淘汰，然后给前缀树拍一份快照，并开始记录接下来收到的请求。论文里的采样量是第一次淘汰前请求数的 **5～15 倍**。假设这里取 10 倍，就是再记录 200 条。收集期间，线上仍然按 LRU 淘汰。
**3. 从同一份快照出发，回放这 200 条请求**
Marconi 在后台按原来的顺序模拟缓存的命中、写入和淘汰。
- $\alpha=0$ 时，只看上次访问时间，命中 2.5 万个 token，命中率 **25%**。
- $\alpha=2$ 时，也考虑每字节能省下多少计算，淘汰顺序可能改变。假设因此命中 3.2 万个 token，命中率 **32%**。
**4. 把胜出的 $\alpha$ 用到之后的淘汰**


**若淘汰父节点，子节点也能使用**
根节点
  └─ P：KV 1–800     + S₈₀₀
       └─ C：KV 801–1000 + S₁₀₀₀

释放 $S_{800}$，把原来属于 $P$ 的 KV 并入 $C$
根节点
  └─ C：KV 1–1000 + S₁₀₀₀

省下的是 **$S_{800}$ 的存储空间**。后续请求如果共享前 1,000 个 token，仍能从第 1,001 个继续。如果只共享前 800 个 token，虽然对应的 KV 还在，但 $S_{800}$ 已经释放，就得退回更早的可用检查点，或者从头计算。

Marconi 让**叶节点和只有一个子节点的节点**参与淘汰。多个子节点共享的分叉点会暂时保留，等分支减少后再纳入候选。命中 $C$ 时，也只更新 $C$ 的访问时间


**访问时间的更新**
缓存命中时，仅刷新用于恢复的节点的最近命中时间。读取祖先节点的 KV 不会刷新祖先节点的时间戳。



**回放**：就是用已经记录下来的请求顺序，重演缓存的命中和淘汰过程。
**快照**：记录某一刻的**前缀缓存树**，作为测试淘汰策略的起点。用于回放。
**checkpoint**:保存的是模型算到哪儿



### 实验验证
token 命中率  $H=\frac{\sum_i h_i}{\sum_i L_i}$
P95 TTFT    95% 请求的首字的时间

Vanilla 关闭前缀缓存，每次都完整执行 Prefill
vLLM+ 每 32 个 token 保存一份状态      **比较密集保存检查点的代价**
SGLang+ 使用与 Marconi 相同的检查点准入规则，淘汰时使用 LRU       **比较淘汰策略**
![[Data/Assets/708308c9820f8c95080fbe867a10d8db_MD5.webp|725]]
**P5 首 token 延迟增加**：混合模型处理短输入本来就快，即使没有缓存命中。一些短请求因为少命中了缓存，需要多做一点 Prefill
**P50 首 token 延迟降低了 74.2 ms，P95 降低了 274.9 ms**：长请求重新处理前缀的计算成本更高，命中后能省下更多计算



![[Data/Assets/76fa41aa3cc71d31f1f492077d963a82_MD5.webp]]
**缓存空间不足时，Marconi 倾向于保留每字节能省下更多计算的前缀**，驱逐策略收益先升后降
**60 GB，压力高**。很多有用的前缀状态无法保留到下次请求到达
**100 GB，压力适中。** FLOP-aware驱逐策略更好
**140 GB，压力低。** 空间变大，刚才竞争的两个前缀更可能同时留下



## HiState
### 动机
1.**前缀匹配成功，模型仍可能需要重算**
	本文解法：
2.**需要的位置可能从未存过**
	本文解法：
3.**存过的状态可能等不到下次访问**
	
4.**多存检查点会挤走其他有用数据**
	
### 贡献
1.
2.
### 实验
1.
2.
### Methodology
1.
2.
### Code——无
***
### 本质
作者视角（一句话总结，在作者看来本文干了一件什么事情）：
	利用 KV 与循环状态在恢复时不同的访问需求，在有限快速内存下保留更多有效恢复位置，降低 Agent 请求的首 token 尾延迟
剖去故事（本文到底干了一件什么事情）：
	作者在做一个资源分配决定：**给定一笔缓存预算，哪些字节最值得留，因为删掉它们以后最可能付出昂贵的重算？** 一段 KV 能服务多个恢复位置；一个中间检查点的价值，则取决于它被再次用到的概率，以及它比上一个存档点多省了多少计算。
### 审稿意见——无
Strengths：
	
Weaknesses：
	
Questions：
	
### 启发
Strengths：
	
Weaknesses：
	
Questions：
	


