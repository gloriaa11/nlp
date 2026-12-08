# 数据说明

来源：ChineseSquad，squad-zen v1.0，由 SQuAD 翻译为中文。
https://github.com/pluto-junzeng/ChineseSquad
使用声明：https://github.com/pluto-junzeng/ChineseSquad#声明

用于本课程学术研究，保留来源声明。此处不另行宣称拥有开放再分发许可。

训练集与验证集来自官方 train，按文章隔离；测试集来自官方 dev。各集合两类题各半：训练 4,000，验证 500，测试 500。文件保留标题、原文、题号、问题、答案及位置、可回答性标签。

baseline/dev-zen-balanced-500.jsonl 是同一测试集的逐题格式，为评分输入。提交包提供已选定数据和无泄漏检查脚本；原始平衡抽样脚本及抽样种子未包含在现有材料中，不能据此重新抽样得到完全相同划分。
