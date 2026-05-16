import json
import os
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from openai import OpenAI, APIError
from pydantic import BaseModel, Field, validator, ValidationError

BASE_DIR = Path(__file__).resolve().parent
LOG_FILE = BASE_DIR / f'product_generator_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_env_file(env_path: str = ".env") -> None:
    """
    Load environment variables from a local .env file if present.
    Existing environment variables take precedence.
    """
    candidate_paths = [
        Path(env_path),
        Path(__file__).resolve().parent / env_path,
    ]

    for path in candidate_paths:
        if not path.exists():
            continue

        logger.info(f"Loading environment variables from: {path}")
        with path.open("r") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue

                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip("'\"")
                os.environ.setdefault(key, value)
        return

    logger.info("No .env file found; using existing environment variables.")


class Product(BaseModel):
    id: str
    name: str
    category: str
    price: float = Field(..., gt=0, description="Price must be positive")
    features: List[str] = []

    @validator('name')
    def name_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError('Name must not be empty')
        return v


def load_json_file(file_path: str) -> dict:
    """
    Load and parse a JSON file.
    Raises: FileNotFoundError, json.JSONDecodeError
    Shows WHERE the error occurred.
    """
    resolved_path = Path(file_path)
    if not resolved_path.is_absolute():
        resolved_path = BASE_DIR / resolved_path

    logger.info(f"Loading JSON from: {resolved_path}")
    try:
        with open(resolved_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        error_msg = (
            f"ERROR in load_json_file(): FileNotFoundError\n"
            f"  Location: File '{resolved_path}' not found\n"
            f"  Current directory: {os.getcwd()}\n"
            f"  Suggestion: Check that the file path is correct and the file exists"
        )
        logger.error(error_msg)
        raise
    except json.JSONDecodeError as e:
        error_msg = (
            f"ERROR in load_json_file(): JSONDecodeError\n"
            f"  Location: File '{resolved_path}', line {e.lineno}, column {e.colno}\n"
            f"  Message: {e.msg}\n"
            f"  Suggestion: Check JSON syntax at line {e.lineno}"
        )
        logger.error(error_msg)
        raise


def validate_product_data(product_dict: dict) -> Optional[Product]:
    """
    Validate a single product dict using Pydantic.
    Returns Product if valid, None if invalid.
    Shows WHICH fields failed and WHY.
    """
    try:
        return Product(**product_dict)
    except ValidationError as e:
        error_msg = (
            f"ERROR in validate_product_data(): ValidationError\n"
            f"  Product ID: {product_dict.get('id', 'unknown')}\n"
            f"  Invalid fields:\n"
        )
        for error in e.errors():
            error_msg += f"    - {error['loc']}: {error['msg']}\n"
        error_msg += f"  Suggestion: Fix the invalid fields listed above"
        logger.error(error_msg)
        return None


def create_product_prompt(product: Product) -> str:
    """Build the OpenAI prompt for a given product."""
    return (
        f"Create a compelling product description for:\n"
        f"Name: {product.name}\n"
        f"Category: {product.category}\n"
        f"Price: ${product.price}\n"
        f"Features: {', '.join(product.features)}\n\n"
        f"Write 2-3 sentences. Be persuasive and specific."
    )


def parse_api_response(response) -> str:
    """Extract text from OpenAI API response object."""
    try:
        return response.choices[0].message.content.strip()
    except (AttributeError, IndexError) as e:
        error_msg = (
            f"ERROR in parse_api_response(): {type(e).__name__}\n"
            f"  Message: {str(e)}\n"
            f"  Suggestion: Check API response structure"
        )
        logger.error(error_msg)
        raise


def format_output(product: Product, description: str) -> dict:
    """Format a product and its description into the output dict."""
    return {
        "product_id": product.id,
        "name": product.name,
        "category": product.category,
        "price": product.price,
        "description": description
    }


class OpenAIWrapper:
    """
    Wrapper around the OpenAI client.
    Adds retry logic with exponential backoff and structured error handling.
    """

    def __init__(self, api_key: str, max_retries: int = 3, timeout: int = 30):
        self.client = OpenAI(api_key=api_key, timeout=timeout)
        self.max_retries = max_retries
        logger.info("OpenAIWrapper initialized")

    def generate_description(self, prompt: str, model: str = "gpt-4o-mini") -> str:
        """
        Call the API to generate a product description.
        Retries up to max_retries times with exponential backoff.
        """
        for attempt in range(self.max_retries):
            try:
                logger.info(f"API call attempt {attempt + 1} of {self.max_retries}")
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}]
                )
                return parse_api_response(response)
            except APIError as e:
                error_msg = (
                    f"ERROR in OpenAIWrapper.generate_description(): APIError\n"
                    f"  Attempt: {attempt + 1} of {self.max_retries}\n"
                    f"  Error type: {type(e).__name__}\n"
                    f"  Status code: {getattr(e, 'status_code', 'N/A')}\n"
                    f"  Message: {str(e)}\n"
                )
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt
                    error_msg += f"  Retrying in {wait_time} seconds..."
                    logger.warning(error_msg)
                    time.sleep(wait_time)
                else:
                    error_msg += f"  Suggestion: Check API key, rate limits, or try again later"
                    logger.error(error_msg)
                    raise


def load_and_validate_products(json_path: str) -> List[Product]:
    """
    Load the JSON file and validate each product.
    Returns only valid products. Logs skipped invalid ones.
    """
    data = load_json_file(json_path)
    raw_products = data.get('products', [])
    logger.info(f"Found {len(raw_products)} raw products in file")

    valid_products = []
    for item in raw_products:
        product = validate_product_data(item)
        if product:
            valid_products.append(product)
        else:
            logger.warning(f"Skipping invalid product: {item.get('id', 'unknown')}")

    logger.info(f"Validated {len(valid_products)} of {len(raw_products)} products")
    return valid_products


def generate_description(product: Product, api_wrapper: OpenAIWrapper) -> str:
    """
    Generate a description for a single product using the API wrapper.
    Shows WHERE API errors occur.
    """
    logger.info(f"Generating description for: {product.name} (ID: {product.id})")
    try:
        prompt = create_product_prompt(product)
        return api_wrapper.generate_description(prompt)
    except APIError as e:
        error_msg = (
            f"ERROR in generate_description(): APIError\n"
            f"  Product: {product.name} (ID: {product.id})\n"
            f"  Message: {str(e)}\n"
            f"  Suggestion: Check API key and rate limits"
        )
        logger.error(error_msg)
        raise


def process_products(products: List[Product], api_wrapper: OpenAIWrapper) -> List[dict]:
    """
    Orchestrate processing of all products.
    Continues if individual products fail.
    """
    results = []
    for product in products:
        try:
            description = generate_description(product, api_wrapper)
            output = format_output(product, description)
            results.append(output)
            logger.info(f"Successfully processed: {product.name}")
        except Exception as e:
            logger.error(f"Failed to process product {product.id}: {str(e)} — skipping")
    return results


def save_results(results: List[dict], output_path: str) -> None:
    """
    Save the results list to a JSON file.
    Shows WHERE file errors occur.
    """
    resolved_path = Path(output_path)
    if not resolved_path.is_absolute():
        resolved_path = BASE_DIR / resolved_path

    logger.info(f"Saving {len(results)} results to {resolved_path}")
    try:
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        with open(resolved_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to: {resolved_path}")
    except IOError as e:
        error_msg = (
            f"ERROR in save_results(): IOError\n"
            f"  Location: Could not write to '{resolved_path}'\n"
            f"  Message: {str(e)}\n"
            f"  Suggestion: Check file path and write permissions"
        )
        logger.error(error_msg)
        raise


def main(json_path: str = "data/products.json", output_path: str = "outputs/results.json"):
    """Main orchestrator. Runs the full pipeline."""
    logger.info("=== Product Description Generator Started ===")
    load_env_file()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error(
            "ERROR in main(): Missing API Key\n"
            "  Suggestion: Put OPENAI_API_KEY in a .env file or set the environment variable"
        )
        return

    api_wrapper = OpenAIWrapper(api_key=api_key)
    products = load_and_validate_products(json_path)

    if not products:
        logger.warning("No valid products to process. Exiting.")
        return

    results = process_products(products, api_wrapper)
    save_results(results, output_path)

    logger.info(f"=== Done. {len(results)} descriptions generated. ===")


if __name__ == "__main__":
    main()
