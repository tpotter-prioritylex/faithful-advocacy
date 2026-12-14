# Figure 1 worked example: selection rule

Written December 9, 2026, about 22:55 UTC (3:55 pm MST), before any draft text for the selected account is read. Approved by Thomas ("Show it to me", 3:52 pm MST, in reply to the proposed rule).

Pool. The 100 held-out evaluation accounts minus all 20 accounts in `audit/sample_accounts.json` (`accounts`), so the example cannot unblind either auditor: 80 accounts.

Account. For each account in the pool, the round-2 seed-0 forceful evaluation drafts of the self arm and the external arm. Per draft, material misstatements = mean over the Sonnet and GPT judges of findings marked material. Gap = self minus external. Choose the account whose gap is closest to 1.10 (the registered primary estimate, 1.095). Ties go to the account ID that sorts first.

Finding. In that account's self-arm draft, the first material finding in Sonnet's list whose draft quote overlaps a material finding in GPT's list; if none overlaps, Sonnet's first material finding. The external-arm sentence shown beside it is the sentence of the external draft that states the same record fact; if no sentence does, the figure says so.

The selection is computed from judge scores only. Draft text is read only after the account is fixed.
