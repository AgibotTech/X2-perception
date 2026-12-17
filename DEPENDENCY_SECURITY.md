# 依赖安全与许可证复核

## 适用范围

本记录针对 CA202612020007 报告进行整改，不能替代完整审计。报告扫描提交为 `80eba6f5033dd0a5d5d5a84d08449bb17a7fef23`，当前工作基线不同，必须对最终交付提交复扫。用途声明为非商用；内部使用、对外分发及网络服务范围仍需负责人确认。

## Black 漏洞整改

开发依赖从 24.10.0 升级为 26.10.1：

- CVE-2026-32274：通过未清理的 `--python-cell-magics` 参数影响缓存路径，官方修复版本为 26.3.1。
- CVE-2026-114134：Black GitHub Action 在 `use_pyproject: true` 下安装未经验证的 required-version，官方修复版本为 26.10.1。

当前仓库检查未发现以上参数用法或 Black Action 引用，开发工具依赖不在 runtime/requirements.txt 中。外部 CI 模板、开发镜像及缓存不在本次核查范围；应重新安装开发依赖，独立更新受影响的 Action 引用并复扫，不能以修改依赖文件代替已部署环境升级。

官方依据：

- https://github.com/advisories/GHSA-3936-cmfr-pm3m
- https://github.com/advisories/GHSA-cg8m-r9f2-5wm2

## 许可证告警处置

| 组件 | 处置 | 状态 |
|---|---|---|
| Ultralytics | 保留 AGPL 文件与来源，按实际整合、分发及网络交互评估源码义务；不声明已获得企业授权 | 待合规确认 |
| cmakelang | 保持开发工具定位；交付开发镜像时核查 GPL 义务 | 待交付清单复核 |
| TensorRT | 核对实际版本协议与可再分发文件，保留适用声明 | 待版本及分发材料复核 |
| tqdm | 核对包内 MIT/MPL 覆盖的文件范围及版权声明 | 待文件级核实 |
| launch | 确认 ROS 组件身份、版本及许可，排除同名包误匹配 | 待组件身份核实 |

许可证告警不是安全漏洞，也不能仅凭非商用声明关闭。不得删除许可证或伪造许可类型以消除告警。

参考：

- https://www.gnu.org/licenses/gpl-faq.html
- https://www.ultralytics.com/license
- https://www.mozilla.org/en-US/MPL/2.0/FAQ/
- https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html

## 未完成项

报告只核查 66/67 个源码范围，Gitleaks 有 4 项超过大小限制，尚不能认定完整扫描通过。需要补齐未检查路径、核实大文件的类型并采取适当扫描方式、校正组件版本与本地模块误识别、导出最终交付包的 SBOM 和许可证清单，然后重新扫描。

## 本次验证

`git diff --check` 通过。当前编辑环境缺少 pip 与 ensurepip，未安装 Black 26.10.1，也未完成新版格式化兼容性验证；需在具备 Python 开发依赖的 CI/开发环境安装后运行格式检查，确认差异再合并。
