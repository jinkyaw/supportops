"""LLM client layer: one interface, provider adapters, retries, typed errors.

Flow: route -> RetryingLLMClient -> ClaudeClient | OpenAIClient -> provider API.
Routes depend only on the LLMClient protocol, never on a vendor SDK.
"""
