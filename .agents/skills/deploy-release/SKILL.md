---
name: deploy-release
description: 用户明确要求发布 GhostSplash 到 GitHub Release、推送发布标签或跟踪发布时使用。核对 VERSION 和 Ghost233 身份，推送版本标签，跟踪 Actions 构建及两项发布资产。
---

# 发布 GhostSplash

1. 在 GhostSplash 仓库检查 `git status --short`、`git remote get-url origin`、`gh api user --jq .login` 和 `gh release list -R Ghost233/GhostSplash`。发布候选须为干净、已验证的提交，目标仓库须为 `Ghost233/GhostSplash`，GitHub 登录和推送账号须为 `Ghost233`。使用包含本次部署工作流的提交。
2. 读取仓库根目录的 `VERSION`。首次使用 `10.0.0`，后续从最近一次正式 GhostSplash 发布按 Home Repo 十进制进位规则确定版本。把新版本写入 `VERSION` 并提交，与用户指定的发布范围核对。标签采用与 `VERSION` 完全相同的三段数字，无 `v` 前缀。用 `git show-ref --verify refs/tags/<版本>` 和 `git ls-remote --tags origin refs/tags/<版本>` 核对标签是否已有记录。
3. 在用户已经明确授权发布时，对已核验的提交创建附注标签 `git tag -a <版本> -m "GhostSplash <版本>" <提交>`，并用 `git push origin refs/tags/<版本>` 推送。推送标签会启动 `GhostSplash release`。用 `git ls-remote origin "refs/tags/<版本>^{}"` 核对远端标签指向的提交。
4. 用 `gh run list -R Ghost233/GhostSplash --workflow release.yml --branch <版本> --event push` 找到对应标签的构建，核对提交后用 `gh run watch <运行 ID> -R Ghost233/GhostSplash --exit-status` 跟踪。构建或上传失败时先读取 `gh run view <运行 ID> --log-failed -R Ghost233/GhostSplash`。瞬时故障可重跑同一次运行，发布作业会补齐已有草稿的资产。源码故障在修正后使用下一版本，保留原标签。
5. 用 `gh release view <版本> -R Ghost233/GhostSplash --json url,tagName,isDraft,isPrerelease,assets` 核对正式 Release。完成条件是 Actions 成功，Release 已公开且含 macOS arm64 运行时归档及其 `.sha256` 文件，两项资产均上传完成。向用户报告 Release 链接和构建结果。
