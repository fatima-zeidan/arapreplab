# Email the analysis with n8n

`arapreplab_email_workflow.json` is an [n8n](https://n8n.io) workflow that puts a web form in front of AraPrepLab.
Someone uploads a spreadsheet of Arabic texts, AraPrepLab analyses it on the same computer, and the results arrive
by email a few minutes later. Nobody needs Python or the app to send a file.

![The workflow](workflow.png)

1. **Upload form** asks for the file, an email address, the text and label columns (optional; AraPrepLab guesses
   them otherwise) and how thorough the run should be.
2. **Run AraPrepLab** sends the file to `arapreplab serve` on the same computer. It runs the same Auto analysis
   as the app: the audit, the experiment, the recommendation, the check on unseen texts, the final model and the
   topics.
3. **Did it work?** checks the answer.
4. **Write the email** builds the message: the recommended cleaning, the scores on unseen texts, the
   plain-language summary, and four attachments (the effects chart, the effects table, the summary and the full
   JSON report).
5. **Email the results** sends it to the address given in the form.
6. **Explain the problem** and **Email the problem** handle every failure: a column that doesn't exist, a file with
   no usable rows, or AraPrepLab not running. The person gets the reason and what to fix instead of nothing.

<img src="form.png" alt="The upload form" width="360">

The data never leaves the computer: n8n and AraPrepLab both run locally, and only the results are emailed. Each
uploaded file, its results and the trained model are kept in `arapreplab_runs` in the home folder, and every run,
successful or not, gets a line in `arapreplab_runs/runs_log.csv`, which opens in Excel.

## Set it up

You need AraPrepLab 0.1.1 or later, Node.js 24, and an email account that allows SMTP. For Gmail, turn on
2-Step Verification and make an app password at myaccount.google.com/apppasswords.

1. Install n8n: `npm install -g n8n@stable`, then start it with `n8n` and open http://localhost:5678.
2. Create a new workflow, open the **⋯** menu at the top right, choose **Import from File** and pick
   `arapreplab_email_workflow.json`.
3. Open **Email the results**. Under **Credential to connect with**, create an SMTP credential: your address as
   the user, the app password, host `smtp.gmail.com`, port `465`, SSL/TLS on. Put your own address in **From
   Email**.
4. Do the same in **Email the problem**.
5. Click **Publish**.

## Use it

1. In a terminal, start AraPrepLab's local service and leave the window open: `arapreplab serve`
2. In a second terminal, start n8n: `n8n`
3. Open http://localhost:5678/form/arapreplab, choose a file, type an email address and press **Analyse**.

Standard takes 5 to 10 minutes for a few thousand texts on a laptop; Quick takes about a third of that.

If n8n runs in Docker, change the URL in **Run AraPrepLab** to `http://host.docker.internal:8765/auto` and start the
service with `arapreplab serve --host 0.0.0.0`. That also makes the service reachable from other computers on your
network, so only do it on a private network.

## How it was tested

Built and run in n8n 2.29.10 on Windows 11 with `arabic_twitter.csv`:

| Test | Email received |
|---|---|
| Standard run, columns left empty | Results: root stemming (ISRI) clearly helps (+0.025 macro-F1), macro-F1 0.874 on unseen texts, the same numbers as the app and the paper |
| Quick run | Results: no step clears the bar after 10 rounds instead of 25, so raw text is kept |
| Text column typed as `review` | "There is no column called 'review'. The columns are: file, tweet, sentiment." |

The service and the command line it relies on are tested without n8n in `tests/test_server.py` and
`tests/test_cli.py`.
