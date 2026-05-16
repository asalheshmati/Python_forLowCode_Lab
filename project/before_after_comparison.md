# Before / After Comparison

## Before
- One large function handled file loading, validation, API calls, and output writing all at once.
- API keys were hardcoded in the script.
- Invalid products were swallowed with a silent `except: pass`, so failures disappeared without explanation.
- Errors did not say where they happened or how to fix them.
- Output was written directly with minimal structure.

## After
- The workflow is split into focused helpers: `load_json_file`, `validate_product_data`, `create_product_prompt`, `parse_api_response`, `process_products`, and `save_results`.
- `OpenAIWrapper` centralizes API access and retry logic.
- Environment loading uses `OPENAI_API_KEY` from `.env` instead of a hardcoded key.
- Validation now reports exactly which product field failed and why.
- File and API errors include the location, the cause, and a short fix suggestion.
- Logging records both the console view and a timestamped log file for later review.
