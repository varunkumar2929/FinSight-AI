# Evaluation and corpus

The local Docker evaluation used the archived editions of these RBI circulars:

- [Customer Protection and Limiting Liability of Customers in Unauthorised Electronic Banking Transactions, July 6, 2017](https://www.rbi.org.in/commonman/Upload/English/Notification/PDFs/NOTI1506072017.PDF)
- [Key Facts Statement for Loans and Advances, April 15, 2024](https://www.rbi.org.in/scripts/FS_Notification.aspx?Id=12663)
- [Inoperative Accounts and Unclaimed Deposits, January 1, 2024](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12589&Mode=0)

The local snapshots and their hashes are described in [results_summary.json](../benchmarks/results_summary.json). The two 2024 PDFs carry withdrawal markings. The evaluation asks about the content of the dated circulars. It does not establish current regulatory requirements.

The public repository includes question sets and aggregate metrics. Original PDF bytes, extracted corpora, full quotations, model weights and local deployment settings remain outside the repository.

For local real-mode evaluation, the corpus loader requires the chunk text, source filename, page, document ID and stable chunk ID. Reviewed chunks can carry publication date, source URL, document title and withdrawal metadata. The policy must allow the relevant identity to read the document. The configuration identifies the embedding, reranking and answer models. The two notebooks and the export script illustrate corpus preparation and benchmarking.

The local HTML form supports one question per submission. The benchmarks include one explicit claim or historical question per case. The fixed regression cases were available during development and measure observed results on this corpus. For exact replication, use the reviewed data export, model versions and original PDFs. Both the original 24-case and the plain-language test sets are in `benchmarks/`.
