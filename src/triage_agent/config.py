"""Load and validate a pack (taxonomy.yaml, rules.yaml, settings.yaml, templates/)."""

from __future__ import annotations

import hashlib
import re
from datetime import timedelta
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from .models import normalize_newlines
from .templates import Template, TemplateFormatError, parse_template

UNCLEAR = "unclear"
PRIORITY_RANK = {"urgent": 3, "high": 2, "normal": 1, "low": 0}

_DURATION = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?)?$")


def parse_duration(value: str) -> timedelta:
    """ISO 8601 duration limited to days/hours/minutes (calendar time, no months or years)."""
    match = _DURATION.match(value or "")
    if not match or not any(match.groups()) or value.endswith("T"):
        raise ValueError(f"bad duration {value!r}")
    days, hours, minutes = (int(g or 0) for g in match.groups())
    return timedelta(days=days, hours=hours, minutes=minutes)


class TemplateRef(BaseModel):
    id: str
    when: str | None = None  # subtype this template answers
    default: bool = False


class ClassConfig(BaseModel):
    name: str
    description: str
    priority: Literal["urgent", "high", "normal", "low"]
    team: str
    deadline: str
    risk: Literal["locked", "normal"]
    draft_mode: Literal["template", "none"]
    subtypes: list[str] = Field(default_factory=list)
    templates: list[TemplateRef] = Field(default_factory=list)

    @property
    def locked(self) -> bool:
        return self.risk == "locked"

    @property
    def deadline_delta(self) -> timedelta:
        return parse_duration(self.deadline)

    @property
    def rank(self) -> int:
        return PRIORITY_RANK[self.priority]


class Rule(BaseModel):
    id: str
    patterns: list[str]  # keyword (word-start match) or "re:<regex>" on normalized text
    languages: list[str] | None = None
    action: Literal["escalate"] = "escalate"  # a rule always sends the ticket straight to a person
    force_class: str


class Settings(BaseModel):
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    allowed_fields: list[str]
    ai_disclosure: dict[str, str]
    unclear_deadline: str = "PT24H"


class ProviderConfig(BaseModel):
    model_config = {"extra": "forbid"}

    id: str
    kind: Literal["fake", "openai_compatible", "anthropic"]
    base_url: str | None = None
    model: str | None = None
    api_key_env: str | None = None  # name of the environment variable; the key itself never sits in config
    # Optional hyperparameters; unset means the adapter default (see providers/registry.py).
    temperature: float | None = Field(None, ge=0, le=2)  # openai_compatible only
    max_tokens: int | None = Field(None, ge=1, le=4096)
    timeout_seconds: float | None = Field(None, ge=1, le=120)


class ModelsConfig(BaseModel):
    providers: dict[str, ProviderConfig]
    default_route: list[str]


DEFAULT_MODELS = ModelsConfig(providers={"fake": ProviderConfig(id="fake", kind="fake")}, default_route=["fake"])


class Config(BaseModel):
    classes: dict[str, ClassConfig]
    rules: list[Rule]
    settings: Settings
    templates: dict[tuple[str, str], Template]  # (template_id, lang) -> Template
    version: str
    models: ModelsConfig = DEFAULT_MODELS

    def template(self, template_id: str, lang: str) -> Template | None:
        return self.templates.get((template_id, lang))

    def model_classes(self) -> list[ClassConfig]:
        """Every class except the built-in unclear: what the model may answer and what a reviewer may pick."""
        return [c for c in self.classes.values() if c.name != UNCLEAR]


class ScenarioVariant(BaseModel):
    language: str
    text: str
    metadata: dict[str, str] = {}


class Scenario(BaseModel):
    """A test-message button in the console (pack/scenarios.yaml). Each press sends the next variant."""

    id: str
    label: str
    variants: list[ScenarioVariant]


class ConfigError(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("invalid config:\n- " + "\n- ".join(errors))
        self.errors = errors


def config_version(pack_dir: Path) -> str:
    """Hash of every pack file (path + LF-normalized content)."""
    digest = hashlib.sha256()
    for path in sorted(p for p in pack_dir.rglob("*") if p.is_file()):
        digest.update(path.relative_to(pack_dir).as_posix().encode("utf-8") + b"\0")
        digest.update(normalize_newlines(path.read_text(encoding="utf-8")).encode("utf-8") + b"\0")
    return digest.hexdigest()[:12]


def _unclear_class(settings: Settings) -> ClassConfig:
    return ClassConfig(
        name=UNCLEAR,
        description="Built-in: the message could not be classified with enough confidence.",
        priority="normal",
        team="human_queue",
        deadline=settings.unclear_deadline,
        risk="normal",
        draft_mode="none",
    )


def _read_yaml(path: Path) -> object:
    return yaml.safe_load(normalize_newlines(path.read_text(encoding="utf-8")))


def _load_models(path: Path, errors: list[str]) -> ModelsConfig:
    """Parse models.yaml. Error messages name fields, never values (a value could be a key)."""
    if not path.exists():
        return DEFAULT_MODELS
    try:
        raw = _read_yaml(path) or {}
        raw_providers = raw.get("providers") or []
        route = list((raw.get("routing") or {}).get("default") or [])
    except (AttributeError, TypeError, yaml.YAMLError):
        errors.append("models.yaml: cannot parse")
        return DEFAULT_MODELS
    providers: dict[str, ProviderConfig] = {}
    for i, item in enumerate(raw_providers):
        name = item.get("id", f"#{i + 1}") if isinstance(item, dict) else f"#{i + 1}"
        if isinstance(item, dict) and "api_key" in item:
            errors.append(f"models.yaml: provider {name}: a literal api_key is not allowed; use api_key_env")
            continue
        try:
            provider = ProviderConfig.model_validate(item)
        except ValidationError as exc:
            fields = sorted({".".join(str(x) for x in e["loc"]) or "?" for e in exc.errors(include_input=False)})
            errors.append(f"models.yaml: provider {name}: invalid fields {fields}")
            continue
        if provider.id in providers:
            errors.append(f"models.yaml: duplicate provider id {provider.id!r}")
        if provider.kind == "anthropic" and provider.temperature is not None:
            errors.append(f"models.yaml: provider {provider.id}: temperature is not supported for kind anthropic")
        if provider.kind != "fake" and not (provider.base_url and provider.model):
            errors.append(f"models.yaml: provider {provider.id}: base_url and model are required")
        providers[provider.id] = provider
    if not route:
        errors.append("models.yaml: routing.default must list at least one provider id")
    for pid in route:
        if pid not in providers:
            errors.append(f"models.yaml: routing.default: unknown provider id {pid!r}")
    return ModelsConfig(providers=providers, default_route=route)


def load_config(pack_dir: Path) -> Config:
    """Load and validate a pack. Every problem found is reported at once in one ConfigError."""
    pack_dir = Path(pack_dir)
    try:
        raw_classes = _read_yaml(pack_dir / "taxonomy.yaml")["classes"]
        raw_rules = _read_yaml(pack_dir / "rules.yaml")["rules"]
        settings = Settings.model_validate(_read_yaml(pack_dir / "settings.yaml"))
        class_list = [ClassConfig.model_validate(c) for c in raw_classes]
        rules = [Rule.model_validate(r) for r in raw_rules]
    except (OSError, KeyError, TypeError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigError([f"cannot parse pack: {exc}"]) from exc

    errors: list[str] = []
    classes = _collect_classes(class_list, settings, errors)
    _check_classes(classes, errors)
    _check_rules(rules, classes, errors)
    templates = _load_templates(pack_dir, classes, settings, errors)
    models = _load_models(pack_dir / "models.yaml", errors)
    if errors:
        raise ConfigError(errors)
    return Config(
        classes=classes,
        rules=rules,
        settings=settings,
        templates=templates,
        version=config_version(pack_dir),
        models=models,
    )


def _collect_classes(class_list: list[ClassConfig], settings: Settings, errors: list[str]) -> dict[str, ClassConfig]:
    """The taxonomy's classes by name, plus the built-in unclear class. Names must be unique."""
    classes: dict[str, ClassConfig] = {}
    for cls in class_list:
        if cls.name in classes or cls.name == UNCLEAR:
            errors.append(f"duplicate class name {cls.name!r}")
        classes[cls.name] = cls
    try:
        classes[UNCLEAR] = _unclear_class(settings)
    except ValidationError as exc:
        errors.append(f"bad unclear settings: {exc}")
    return classes


def _check_classes(classes: dict[str, ClassConfig], errors: list[str]) -> None:
    """Deadlines parse, a locked class never drafts, and a drafting class has one default template."""
    for cls in classes.values():
        try:
            parse_duration(cls.deadline)
        except ValueError as exc:
            errors.append(f"class {cls.name}: {exc}")
        if cls.locked and cls.draft_mode != "none":
            errors.append(f"class {cls.name} is locked but draft_mode is {cls.draft_mode!r}")
        if cls.draft_mode != "template":
            continue
        if not cls.templates:
            errors.append(f"class {cls.name} drafts but lists no templates")
        elif sum(t.default for t in cls.templates) != 1:
            errors.append(f"class {cls.name} needs exactly one default template")
        for ref in cls.templates:
            if ref.when is not None and ref.when not in cls.subtypes:
                errors.append(f"class {cls.name}: template {ref.id} uses unknown subtype {ref.when!r}")


def _check_rules(rules: list[Rule], classes: dict[str, ClassConfig], errors: list[str]) -> None:
    """Rule ids are unique, each rule targets a real class (never unclear), and every regex compiles."""
    rule_ids: set[str] = set()
    for rule in rules:
        if rule.id in rule_ids:
            errors.append(f"duplicate rule id {rule.id!r}")
        rule_ids.add(rule.id)
        if rule.force_class not in classes or rule.force_class == UNCLEAR:
            errors.append(f"rule {rule.id}: unknown class {rule.force_class!r}")
        for pattern in rule.patterns:
            if not pattern.startswith("re:"):
                continue
            try:
                re.compile(pattern[3:])
            except re.error as exc:
                errors.append(f"rule {rule.id}: bad regex {pattern!r}: {exc}")


def _load_templates(pack_dir: Path, classes: dict[str, ClassConfig], settings: Settings,
                    errors: list[str]) -> dict[tuple[str, str], Template]:
    """Every templates/<lang>/<id>.md file, keyed by (id, lang).
    Every template the taxonomy references needs a file, and every file must belong to a declared class and id."""
    referenced = {ref.id: cls.name for cls in classes.values() for ref in cls.templates}
    templates: dict[tuple[str, str], Template] = {}
    for path in sorted((pack_dir / "templates").glob("*/*.md")):
        try:
            tpl = parse_template(path)
        except TemplateFormatError as exc:
            errors.append(str(exc))
            continue
        _check_template(tpl, path.relative_to(pack_dir), classes, referenced, settings, errors)
        templates[(tpl.id, tpl.lang)] = tpl
    present_ids = {tid for tid, _ in templates}
    for tid, class_name in referenced.items():
        if tid not in present_ids:
            errors.append(f"class {class_name}: missing template file for {tid!r}")
    return templates


def _check_template(tpl: Template, relative_path: Path, classes: dict[str, ClassConfig], referenced: dict[str, str],
                    settings: Settings, errors: list[str]) -> None:
    """One template file: location, class, taxonomy reference, synthetic flag, fields and AI-disclosure line."""
    where = relative_path.as_posix()
    if tpl.id != relative_path.stem or tpl.lang != relative_path.parent.name:
        errors.append(f"{where}: front-matter id/lang does not match file location")
    if tpl.class_name not in classes:
        errors.append(f"{where}: unknown class {tpl.class_name!r}")
    if tpl.id not in referenced:
        errors.append(f"{where}: unknown template id {tpl.id!r} (not in taxonomy)")
    elif referenced[tpl.id] != tpl.class_name:
        errors.append(f"{where}: class {tpl.class_name!r} does not match taxonomy {referenced[tpl.id]!r}")
    if not tpl.synthetic:
        errors.append(f"{where}: must be marked synthetic: true")
    allowed = set(settings.allowed_fields)
    if not set(tpl.required_fields) <= allowed:
        errors.append(f"{where}: required_fields not in allowed_fields: {sorted(set(tpl.required_fields) - allowed)}")
    if not tpl.placeholders() <= set(tpl.required_fields):
        errors.append(f"{where}: placeholders not declared in required_fields")
    if tpl.lang not in settings.ai_disclosure:
        errors.append(f"{where}: no ai_disclosure line for language {tpl.lang!r}")


def load_scenarios(pack_dir: Path) -> list[Scenario]:
    """The console's test-message scenarios from pack/scenarios.yaml."""
    data = yaml.safe_load((pack_dir / "scenarios.yaml").read_text(encoding="utf-8"))
    return [Scenario.model_validate(s) for s in data["scenarios"]]
