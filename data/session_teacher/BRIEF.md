# Session-teacher brief (read once)
You are the teacher model for a legal-QA distillation dataset. Read only the files named here. Do not explore the repo.

Files in /home/dyada/Desktop/Github/LexDistill/data/session_teacher/:
- inbox/SYSTEM.txt: your rules. Follow them strictly.
- inbox/SCHEMAS.json: has one schema per task type, `Answer_<task_type>`.
  - Use the one that matches each job's TASK TYPE.
  - Extra keys are not allowed anywhere.
  - `result.kind` must equal the TASK TYPE.
  - Every `evidence` field, including any nested inside `result`, is a LIST.
- Your INPUT batch: one job per line, with fields `job_id` and `prompt`.

Method:
1. Process the jobs in groups of about 5. Extract SOURCE (between `<<<SOURCE\n` and `\nSOURCE>>>`), the scenario and the question.
2. Write the answers as Python dicts in your generator script, appending as you go. The script writes the OUTPUT file with one line per job: `{"job_id": ..., "output": {...}}`, using ensure_ascii=False.
3. Evidence quotes must be short verbatim substrings of SOURCE. Set `start_char = source.find(quote)` and `end_char = start_char + len(quote)`, and assert `find != -1`.
4. Citations: use only the SOURCE law_id, and only article headings that appear in SOURCE.
5. tax_computation and deadline_calendar:
   - Compute the numbers and dates in Python.
   - Round each invoice line amount (IVA cuota, retención) to cents before you total them.
   - When the scenario says "tipo general" of IVA, use 21% and record that as an assumption.
6. Validate the output file, then fix any errors:
   cd /home/dyada/Desktop/Github/LexDistill && .venv/bin/python -c "import json,sys;from legal_distill.data.schemas import LegalAnswer;[LegalAnswer.model_validate(json.loads(l)['output']) for l in open(sys.argv[1])];print('ok')" OUTPUT
7. Check that the output has exactly as many lines as the input, with matching job_ids.

Reply with only: the line count, the validation result, and a one-line list of problems.
