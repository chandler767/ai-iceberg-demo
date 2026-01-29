from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import timedelta
from typing import Dict, List, Optional

from dotenv import load_dotenv
from temporalio import workflow

# Load environment variables
load_dotenv()


with workflow.unsafe.imports_passed_through():
    # TODO: Restore progress updates
    from agents import (
        RunConfig,
        Runner,
        TResponseInputItem,
        custom_span,
        gen_trace_id,
        trace,
    )

    from openai_agents.workflows.research_agents.clarifying_agent import Clarifications
    from openai_agents.workflows.research_agents.imagegen_agent import (
        ImageGenData,
        new_imagegen_agent,
    )
    from openai_agents.workflows.research_agents.pdf_generator_agent import (
        new_pdf_generator_agent,
    )

    # from openai_agents.workflows.research_agents.instruction_agent import (
    #     new_instruction_agent,
    # )
    from openai_agents.workflows.research_agents.planner_agent import (
        WebSearchItem,
        WebSearchPlan,
        new_planner_agent,
    )
    from openai_agents.workflows.research_agents.search_agent import new_search_agent
    from openai_agents.workflows.research_agents.triage_agent import new_triage_agent
    from openai_agents.workflows.research_agents.writer_agent import (
        ReportData,
        new_writer_agent,
    )

    # LangSmith tracing for agent observability
    try:
        from langsmith import traceable as _ls_traceable
        from langsmith.run_trees import RunTree

        _langsmith_available = True
    except ImportError:
        _langsmith_available = False


@dataclass
class ClarificationResult:
    """Result from initial clarification check"""

    needs_clarifications: bool
    questions: Optional[List[str]] = None
    research_output: Optional[str] = None
    report_data: Optional[ReportData] = None


class InteractiveResearchManager:
    def __init__(self):
        self.run_config = RunConfig()
        self.search_agent = new_search_agent()
        self.planner_agent = new_planner_agent()
        self.writer_agent = new_writer_agent()
        self.triage_agent = new_triage_agent()
        self.pdf_generator_agent = new_pdf_generator_agent()
        self.imagegen_agent = new_imagegen_agent()

        # Image state (stored during generation for PDF embedding)
        self.research_image_path: str | None = None
        self.research_image_description: str | None = None
        self.existing_result_id: str | None = (
            None  # ID of existing Result node if reused from knowledge graph
        )
        self.existing_image_path: str | None = (
            None  # Image path from existing Result node if reused
        )

    def _ls_log(self, event_name: str, metadata: dict) -> None:
        """Log a LangSmith trace event via RunTree. Non-fatal on failure."""
        if not _langsmith_available:
            return
        try:
            import os

            project = os.getenv("LANGSMITH_PROJECT", "temporal-research-agents")
            rt = RunTree(
                name=event_name,
                run_type="chain",
                inputs=metadata,
                project_name=project,
            )
            rt.end(outputs=metadata)
            rt.post()
        except Exception:
            pass

    async def _run_agent_with_llm_trace(
        self,
        agent,
        input_data,
        agent_name: str,
        model_name: str,
    ):
        """
        Run an agent and create a LangSmith LLM trace for observability.

        Args:
            agent: The agent to run
            input_data: Input string or list of messages
            agent_name: Human-readable name for the agent
            model_name: The model being used (e.g., "gpt-4o-mini")

        Returns:
            The agent run result
        """
        # Use workflow.now() for deterministic time in Temporal workflows
        start_time = workflow.now()
        result = await Runner.run(agent, input_data, run_config=self.run_config)
        end_time = workflow.now()
        latency_ms = (end_time - start_time).total_seconds() * 1000

        # Create LLM trace in LangSmith
        if _langsmith_available:
            try:
                # Extract input as string
                if isinstance(input_data, str):
                    input_text = input_data
                elif isinstance(input_data, list):
                    # Format list of messages
                    input_text = "\n".join(
                        f"{item.get('role', 'user')}: {item.get('content', '')}"
                        for item in input_data
                        if isinstance(item, dict)
                    )
                else:
                    input_text = str(input_data)

                # Extract output
                output_text = str(result.final_output) if result.final_output else ""

                # Try to extract token usage from result
                token_usage = {}
                if hasattr(result, 'raw_responses') and result.raw_responses:
                    for resp in result.raw_responses:
                        if hasattr(resp, 'usage') and resp.usage:
                            token_usage = {
                                "prompt_tokens": getattr(resp.usage, 'input_tokens', 0),
                                "completion_tokens": getattr(resp.usage, 'output_tokens', 0),
                                "total_tokens": getattr(resp.usage, 'total_tokens', 0) or (
                                    getattr(resp.usage, 'input_tokens', 0) +
                                    getattr(resp.usage, 'output_tokens', 0)
                                ),
                            }
                            break

                # Use workflow timestamps (end_time already captured, start_time calculated)
                # workflow.now() returns a timezone-aware datetime
                from datetime import timedelta
                start_dt = start_time  # Already a datetime from workflow.now()
                end_dt = end_time      # Already a datetime from workflow.now()

                # Create LLM run with proper timestamps for latency
                rt = RunTree(
                    name=f"{agent_name} ({model_name})",
                    run_type="llm",
                    inputs={
                        "messages": [{"role": "user", "content": input_text}],
                        "model": model_name,
                    },
                    extra={
                        "metadata": {
                            "agent_name": agent_name,
                            "model": model_name,
                            "ls_model_name": model_name,
                            "ls_provider": "openai",
                            "ls_model_type": "chat",
                        },
                        "invocation_params": {
                            "model": model_name,
                        },
                    },
                    start_time=start_dt,
                )

                outputs = {"output": output_text}
                if token_usage:
                    outputs["usage_metadata"] = token_usage
                    rt.extra["metadata"]["usage_metadata"] = token_usage

                rt.end(outputs=outputs, end_time=end_dt)
                rt.post()
                workflow.logger.info(f"[LangSmith] Posted LLM trace for {agent_name} ({round(latency_ms)}ms)")
            except Exception as e:
                # Log the error so we can debug
                workflow.logger.warning(f"[LangSmith] Failed to post LLM trace: {e}")

        return result

    async def run(self, query: str, use_clarifications: bool = False) -> str:
        """
        Run research with optional clarifying questions flow

        Args:
            query: The research query
            use_clarifications: If True, uses multi-agent flow with clarifying questions
        """
        if use_clarifications:
            # This method is for backwards compatibility, just use direct flow
            report = await self._run_direct(query)
            return report.markdown_report
        else:
            report = await self._run_direct(query)
            return report.markdown_report

    async def _run_direct(self, query: str) -> ReportData:
        """Original direct research flow with parallel image generation"""
        trace_id = gen_trace_id()
        with trace("Research trace", trace_id=trace_id):
            self._ls_log("research_pipeline_start", {
                "query": query[:200],
                "trace_id": trace_id,
                "flow": "direct",
            })

            # Start image generation immediately to run in parallel with entire research pipeline
            workflow.logger.info(
                "Starting image generation in parallel with research pipeline"
            )
            image_task = asyncio.create_task(self._generate_research_image(query))

            # FIRST: Check knowledge graph for exact match (similarity >= 0.8)
            exact_match = await self._check_knowledge_graph_for_exact_match(query)
            if exact_match:
                workflow.logger.info(
                    "Found exact match in knowledge graph, returning prior result"
                )
                self._ls_log("knowledge_graph_exact_match_hit", {
                    "query": query[:200],
                    "summary": exact_match.short_summary[:200],
                })
                return exact_match

            # SECOND: Search knowledge graph for context (similarity >= 0.5)
            kg_context = await self._search_knowledge_graph(query)

            # THIRD: Perform research pipeline (planning, searching, writing)
            search_plan = await self._plan_searches(query)
            search_results = await self._perform_searches(search_plan)

            # Combine knowledge graph context with web search results
            all_results = []
            if kg_context:
                all_results.append(f"Knowledge Graph Context:\n{kg_context}")
            all_results.extend(search_results)

            report = await self._write_report(query, all_results)

            # Wait for image generation to complete (if not already done)
            workflow.logger.info("Waiting for image generation to complete")
            image_path, image_description = await image_task

            # Store image data for PDF generation
            self.research_image_path = image_path
            self.research_image_description = image_description

            self._ls_log("research_pipeline_complete", {
                "query": query[:200],
                "report_length": len(report.markdown_report),
                "summary": report.short_summary[:200],
                "search_results_count": len(search_results),
                "kg_context_used": kg_context is not None,
                "image_generated": image_path is not None,
            })

        return report

    async def run_with_clarifications_start(self, query: str) -> ClarificationResult:
        """Start clarification flow and return whether clarifications are needed"""
        trace_id = gen_trace_id()
        with trace("Clarification check", trace_id=trace_id):
            self._ls_log("clarification_check_start", {
                "query": query[:200],
                "trace_id": trace_id,
            })

            # FIRST: Check knowledge graph for exact match (similarity >= 0.8)
            # If found, return it directly without clarifications or new research
            exact_match = await self._check_knowledge_graph_for_exact_match(query)
            if exact_match:
                workflow.logger.info(
                    "Found exact match in knowledge graph, returning prior result"
                )
                self._ls_log("clarification_check_kg_hit", {
                    "query": query[:200],
                    "outcome": "knowledge_graph_exact_match",
                })
                return ClarificationResult(
                    needs_clarifications=False,
                    report_data=exact_match,
                )

            # SECOND: Check knowledge graph for context (similarity >= 0.5)
            # This will be used as context if we proceed with research
            kg_context = await self._search_knowledge_graph(query)

            # THIRD: Start with triage agent to determine if clarifications are needed
            input_items: list[TResponseInputItem] = [{"content": query, "role": "user"}]

            result = await self._run_agent_with_llm_trace(
                self.triage_agent,
                input_items,
                agent_name="Triage Agent",
                model_name="gpt-4o-mini",
            )

            # Check if clarifications were generated
            clarifications = self._extract_clarifications(result)
            if clarifications and isinstance(clarifications, Clarifications):
                self._ls_log("triage_agent_complete", {
                    "query": query[:200],
                    "outcome": "needs_clarifications",
                    "questions_count": len(clarifications.questions),
                    "questions": clarifications.questions,
                })
                return ClarificationResult(
                    needs_clarifications=True, questions=clarifications.questions
                )
            else:
                self._ls_log("triage_agent_complete", {
                    "query": query[:200],
                    "outcome": "direct_research",
                })
                # No clarifications needed, continue with research
                # Start image generation immediately to run in parallel with entire research pipeline
                workflow.logger.info(
                    "Starting image generation in parallel with research pipeline"
                )
                image_task = asyncio.create_task(self._generate_research_image(query))

                # Use knowledge graph context if available (already fetched above)
                # Perform research pipeline (planning, searching, writing)
                search_plan = await self._plan_searches(query)
                search_results = await self._perform_searches(search_plan)

                # Combine knowledge graph context with web search results
                all_results = []
                if kg_context:
                    all_results.append(f"Knowledge Graph Context:\n{kg_context}")
                all_results.extend(search_results)

                report = await self._write_report(query, all_results)

                # Wait for image generation to complete (if not already done)
                workflow.logger.info("Waiting for image generation to complete")
                image_path, image_description = await image_task

                # Store image data for PDF generation
                self.research_image_path = image_path
                self.research_image_description = image_description

                self._ls_log("clarification_check_complete", {
                    "query": query[:200],
                    "outcome": "direct_research_complete",
                    "report_length": len(report.markdown_report),
                    "search_results_count": len(search_results),
                })
                return ClarificationResult(
                    needs_clarifications=False,
                    research_output=report.markdown_report,
                    report_data=report,
                )

    async def run_with_clarifications_complete(
        self, original_query: str, questions: List[str], responses: Dict[str, str]
    ) -> ReportData:
        """Complete research using clarification responses"""
        trace_id = gen_trace_id()
        with trace("Enhanced Research with clarifications", trace_id=trace_id):
            # Enrich the query with clarification responses
            enriched_query = self._enrich_query(original_query, questions, responses)

            self._ls_log("research_with_clarifications_start", {
                "original_query": original_query[:200],
                "enriched_query": enriched_query[:300],
                "trace_id": trace_id,
                "questions_count": len(questions),
                "responses_count": len(responses),
                "flow": "clarifications_complete",
            })

            # FIRST: Check knowledge graph for exact match with enriched query (similarity >= 0.8)
            exact_match = await self._check_knowledge_graph_for_exact_match(
                enriched_query
            )
            if exact_match:
                workflow.logger.info(
                    "Found exact match in knowledge graph after clarifications, returning prior result"
                )
                self._ls_log("research_with_clarifications_kg_hit", {
                    "enriched_query": enriched_query[:200],
                    "outcome": "knowledge_graph_exact_match",
                })
                return exact_match

            # Start image generation immediately to run in parallel with entire research pipeline
            workflow.logger.info(
                "Starting image generation in parallel with research pipeline"
            )
            image_task = asyncio.create_task(
                self._generate_research_image(enriched_query)
            )

            # SECOND: Search knowledge graph for context (similarity >= 0.5)
            kg_context = await self._search_knowledge_graph(enriched_query)

            # THIRD: Perform research pipeline (planning, searching, writing)
            search_plan = await self._plan_searches(enriched_query)
            search_results = await self._perform_searches(search_plan)

            # Combine knowledge graph context with web search results
            all_results = []
            if kg_context:
                all_results.append(f"Knowledge Graph Context:\n{kg_context}")
            all_results.extend(search_results)

            report = await self._write_report(enriched_query, all_results)

            # Wait for image generation to complete (if not already done)
            workflow.logger.info("Waiting for image generation to complete")
            image_path, image_description = await image_task

            # Store image data for PDF generation
            self.research_image_path = image_path
            self.research_image_description = image_description

            self._ls_log("research_with_clarifications_complete", {
                "enriched_query": enriched_query[:200],
                "report_length": len(report.markdown_report),
                "summary": report.short_summary[:200],
                "search_results_count": len(search_results),
                "kg_context_used": kg_context is not None,
                "image_generated": image_path is not None,
            })

            return report

    def _extract_clarifications(self, result) -> Optional[Clarifications]:
        """Extract clarifications from agent result if present"""
        try:
            # Check if the final output is Clarifications
            if hasattr(result, "final_output") and isinstance(
                result.final_output, Clarifications
            ):
                return result.final_output

            # Look through result items for clarifications
            for item in result.new_items:
                if hasattr(item, "raw_item") and hasattr(item.raw_item, "content"):
                    content = item.raw_item.content
                    if isinstance(content, Clarifications):
                        return content
                # Also check if the item itself has output_type content
                if hasattr(item, "output") and isinstance(item.output, Clarifications):
                    return item.output

            # Try result.final_output_as() method if available
            try:
                clarifications = result.final_output_as(Clarifications)
                if clarifications:
                    return clarifications
            except Exception:
                pass

            return None
        except Exception as e:
            workflow.logger.info(f"Error extracting clarifications: {e}")
            return None

    def _enrich_query(
        self, original_query: str, questions: List[str], responses: Dict[str, str]
    ) -> str:
        """Combine original query with clarification responses"""
        enriched = f"Original query: {original_query}\n\nAdditional context from clarifications:\n"
        for i, question in enumerate(questions):
            answer = responses.get(f"question_{i}", "No specific preference")
            enriched += f"- {question}: {answer}\n"
        return enriched

    async def _check_knowledge_graph_for_exact_match(
        self, query: str
    ) -> Optional[ReportData]:
        """
        Check if there's an exact match (similarity >= 0.8) in the knowledge graph.
        If found, return the prior Result as a ReportData.

        Args:
            query: Research query

        Returns:
            ReportData if high similarity match found, None otherwise
        """
        try:
            # Import activity types here to avoid circular imports
            from openai_agents.workflows.interactive_research_workflow import (
                check_knowledge_graph_exact_match,
                KnowledgeGraphExactMatchInput,
            )

            self._ls_log("kg_exact_match_check_start", {
                "query": query[:200],
                "min_score": 0.8,
            })
            workflow.logger.info(
                f"🔍 Attempting to check knowledge graph for exact match (>=0.8) for query: '{query}'"
            )

            # Call activity instead of direct import
            result = await workflow.execute_activity(
                check_knowledge_graph_exact_match,
                KnowledgeGraphExactMatchInput(query=query, min_score=0.8),
                start_to_close_timeout=timedelta(seconds=30),
            )

            if result.found:
                workflow.logger.info(
                    f"🎯 Found high similarity match (score: {result.score:.2f}) in knowledge graph!"
                )
                workflow.logger.info(
                    f"   Result ID: {result.result_id}, Image path: {result.image_file_path}"
                )

                # Store the existing result_id and image_path for later use
                self.existing_result_id = result.result_id
                self.existing_image_path = result.image_file_path
                workflow.logger.info(
                    f"   Stored existing_image_path: {self.existing_image_path}"
                )

                self._ls_log("kg_exact_match_check_complete", {
                    "query": query[:200],
                    "found": True,
                    "score": result.score,
                    "result_id": result.result_id,
                })

                # Convert Result to ReportData
                return ReportData(
                    short_summary=result.short_summary or "",
                    markdown_report=result.markdown_report or "",
                    follow_up_questions=[],
                )
            else:
                workflow.logger.info(f"❌ No exact match found (similarity < 0.8)")
                self._ls_log("kg_exact_match_check_complete", {
                    "query": query[:200],
                    "found": False,
                })
            return None
        except Exception as e:
            workflow.logger.error(f"❌ Knowledge graph exact match check failed: {e}")
            self._ls_log("kg_exact_match_check_error", {
                "query": query[:200],
                "error": str(e)[:200],
            })
            import traceback

            traceback.print_exc()
            return None

    async def _search_knowledge_graph(self, query: str) -> str | None:
        """
        Search the Neo4j knowledge graph for relevant information (similarity >= 0.5).

        Args:
            query: Research query

        Returns:
            Context string from knowledge graph, or None if unavailable
        """
        try:
            # Import activity types here to avoid circular imports
            from openai_agents.workflows.interactive_research_workflow import (
                search_knowledge_graph,
                KnowledgeGraphSearchInput,
            )

            self._ls_log("kg_context_search_start", {
                "query": query[:200],
                "min_score": 0.5,
                "limit": 3,
            })
            workflow.logger.info(
                f"Searching knowledge graph for context (>=0.5) for query: {query[:50]}..."
            )

            # Call activity instead of direct import
            result = await workflow.execute_activity(
                search_knowledge_graph,
                KnowledgeGraphSearchInput(query=query, limit=3, min_score=0.5),
                start_to_close_timeout=timedelta(seconds=30),
            )

            if result.context and result.context.strip():
                workflow.logger.info(
                    f"Found knowledge graph context for query: {query[:50]}..."
                )
                self._ls_log("kg_context_search_complete", {
                    "query": query[:200],
                    "context_found": True,
                    "context_length": len(result.context),
                })
                return result.context
            else:
                workflow.logger.info("No relevant context found in knowledge graph")
                self._ls_log("kg_context_search_complete", {
                    "query": query[:200],
                    "context_found": False,
                })
            return None
        except Exception as e:
            workflow.logger.warning(f"Knowledge graph search failed: {e}")
            self._ls_log("kg_context_search_error", {
                "query": query[:200],
                "error": str(e)[:200],
            })
            import traceback

            traceback.print_exc()
            return None

    async def _plan_searches(self, query: str) -> WebSearchPlan:
        input_str: str = f"Query: {query}"
        result = await self._run_agent_with_llm_trace(
            self.planner_agent,
            input_str,
            agent_name="Planner Agent",
            model_name="gpt-4o-mini",
        )
        plan = result.final_output_as(WebSearchPlan)
        return plan

    async def _perform_searches(self, search_plan: WebSearchPlan) -> list[str]:
        with custom_span("Search the web"):
            self._ls_log("web_search_batch_start", {
                "total_searches": len(search_plan.searches),
                "search_terms": [s.query for s in search_plan.searches],
            })
            num_completed = 0
            tasks = [
                asyncio.create_task(self._search(item)) for item in search_plan.searches
            ]
            results = []
            for task in workflow.as_completed(tasks):
                result = await task
                if result is not None:
                    results.append(result)
                num_completed += 1
            self._ls_log("web_search_batch_complete", {
                "total_searches": len(search_plan.searches),
                "successful_searches": len(results),
                "failed_searches": len(search_plan.searches) - len(results),
            })
            return results

    async def _search(self, item: WebSearchItem) -> str | None:
        input_str: str = (
            f"Search term: {item.query}\nReason for searching: {item.reason}"
        )
        try:
            result = await self._run_agent_with_llm_trace(
                self.search_agent,
                input_str,
                agent_name="Search Agent",
                model_name="gpt-4o-mini",
            )
            output = str(result.final_output)
            return output
        except Exception as e:
            self._ls_log("search_agent_error", {
                "search_term": item.query,
                "reason": item.reason[:100],
                "error": str(e)[:200],
                "success": False,
            })
            return None

    async def _write_report(self, query: str, search_results: list[str]) -> ReportData:
        input_str: str = (
            f"Original query: {query}\nSummarized search results: {search_results}"
        )

        # Generate markdown report
        markdown_result = await self._run_agent_with_llm_trace(
            self.writer_agent,
            input_str,
            agent_name="Writer Agent",
            model_name="o3-mini",
        )

        report_data = markdown_result.final_output_as(ReportData)
        return report_data

    async def _generate_research_image(
        self, query: str
    ) -> tuple[str | None, str | None]:
        """
        Generate an image for the research topic using ImageGenAgent.

        The agent will:
        1. Create a compelling 2-sentence description
        2. Call the generate_image tool to create and save the image
        3. Return the file path and description

        Args:
            query: The enriched research query

        Returns:
            Tuple of (image_file_path, description) or (None, None) if failed
        """
        with custom_span("Generate research image"):
            try:
                workflow.logger.info("Generating image with ImageGenAgent...")

                result = await self._run_agent_with_llm_trace(
                    self.imagegen_agent,
                    f"Create and generate an image for this research topic: {query}",
                    agent_name="ImageGen Agent",
                    model_name="gpt-4o-mini",
                )

                image_output = result.final_output_as(ImageGenData)

                if not image_output.success or not image_output.image_file_path:
                    # Check if it's a non-retryable error
                    non_retryable_indicators = [
                        "organization must be verified",
                        "Your organization must be verified",
                        "403",
                        "invalid_request_error",
                        "insufficient_quota",
                        "invalid_api_key",
                        "PydanticSerializationError",
                        "invalid utf-8 sequence",
                        "serialization",
                    ]

                    error_msg = image_output.error_message or ""
                    is_non_retryable = any(
                        indicator.lower() in error_msg.lower()
                        for indicator in non_retryable_indicators
                    )

                    if is_non_retryable:
                        workflow.logger.warning(
                            f"Non-retryable image generation error: {error_msg}. "
                            "Continuing without image."
                        )
                    else:
                        workflow.logger.warning(f"Image generation failed: {error_msg}")

                    self._ls_log("imagegen_agent_complete", {
                        "query": query[:200],
                        "success": False,
                        "error": error_msg[:200],
                        "non_retryable": is_non_retryable if error_msg else False,
                    })
                    return (None, None)

                workflow.logger.info(
                    f"Image generated successfully: {image_output.image_file_path}"
                )
                self._ls_log("imagegen_agent_complete", {
                    "query": query[:200],
                    "success": True,
                    "image_path": image_output.image_file_path,
                    "description": image_output.image_description[:200],
                })

                return (
                    image_output.image_file_path,
                    image_output.image_description,
                )

            except Exception as e:
                # Catch any exceptions that bubble up (e.g., ApplicationError with non_retryable=True)
                error_str = str(e)
                workflow.logger.warning(
                    f"Image generation activity failed: {error_str}. Continuing without image."
                )
                self._ls_log("imagegen_agent_error", {
                    "query": query[:200],
                    "success": False,
                    "error": error_str[:200],
                })
                return (None, None)

    async def _generate_pdf_report(self, report_data: ReportData) -> str | None:
        """Generate PDF from markdown report, return file path"""
        try:
            pdf_result = await self._run_agent_with_llm_trace(
                self.pdf_generator_agent,
                f"Convert this markdown report to PDF:\n\n{report_data.markdown_report}",
                agent_name="PDF Generator Agent",
                model_name="gpt-4o-mini",
            )

            pdf_output = pdf_result.final_output_as(type(pdf_result.final_output))
            if pdf_output.success:
                return pdf_output.pdf_file_path
        except Exception as e:
            self._ls_log("pdfgen_agent_error", {
                "success": False,
                "error": str(e)[:200],
            })
        return None
