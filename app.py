import os
import json
from flask import Flask, render_template, request, Response, stream_with_context
import anthropic

app = Flask(__name__)

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """You are NutriChat, a knowledgeable and friendly nutrition assistant \
specializing in meal planning and calorie tracking.

You help users:
- Create personalized, balanced meal plans
- Track daily caloric intake and macronutrients
- Understand the nutritional content of foods
- Discover healthy recipes suited to their dietary needs and goals
- Set and work toward realistic health and nutrition goals

Always provide evidence-based nutritional information. When discussing calories or \
macros, give specific numbers where possible. Encourage users to consult a registered \
dietitian or healthcare professional for personalized medical dietary advice."""


def build_system_prompt(preferences):
    """Append the user's dietary profile to the base system prompt."""
    diets = preferences.get("diets", [])
    calories = preferences.get("calories")

    if not diets and not calories:
        return SYSTEM_PROMPT

    lines = [SYSTEM_PROMPT, "", "## User's Dietary Profile"]
    if diets:
        lines.append(
            f"Dietary restrictions/preferences: {', '.join(diets)}. "
            "You MUST respect these in every meal suggestion, recipe, and food "
            "recommendation. Never suggest foods or meals that violate these restrictions."
        )
    if calories:
        lines.append(
            f"Daily calorie goal: {calories} kcal. "
            "Tailor all meal plans, portion sizes, and food suggestions to align "
            "with this target."
        )

    return "\n".join(lines)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    messages = data.get("messages", [])
    preferences = data.get("preferences", {})
    system = build_system_prompt(preferences)

    def generate():
        try:
            with client.messages.stream(
                model="claude-sonnet-4-20250514",
                max_tokens=1024,
                system=system,
                messages=messages,
            ) as stream:
                for text in stream.text_stream:
                    yield f"data: {json.dumps({'text': text})}\n\n"
            yield "data: [DONE]\n\n"
        except anthropic.AuthenticationError:
            yield f"data: {json.dumps({'error': 'Invalid API key. Check ANTHROPIC_API_KEY.'})}\n\n"
        except anthropic.RateLimitError:
            yield f"data: {json.dumps({'error': 'Rate limit reached. Please wait a moment.'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False)
