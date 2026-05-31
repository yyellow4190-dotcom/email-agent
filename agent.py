import os
import json
import concurrent.futures
import time
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from typing import Optional

load_dotenv()

# ── 설정 ──────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MAX_WORKERS = 4

DATA_DIR      = "data"
DUMMY_DIR     = "dummy_mails"
OUTPUT_DIR    = "output"
REPORT_DIR    = "report"

INBOX_PATH    = os.path.join(DATA_DIR,   "inbox.json")
SPAM_PATH     = os.path.join(OUTPUT_DIR, "spam.json")
REPLY_PATH    = os.path.join(OUTPUT_DIR, "replies.json")
SCHEDULE_PATH = os.path.join(OUTPUT_DIR, "schedule.json")
REPORT_PATH   = os.path.join(REPORT_DIR, "report.json")

for d in [DATA_DIR, DUMMY_DIR, OUTPUT_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)


# ── JSON 유틸 ─────────────────────────────────────────
def load_json(path, default_type=list):
    if not os.path.exists(path):
        return default_type()
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def append_json(path, item):
    data = load_json(path, list)
    data.append(item)
    save_json(path, data)


# ── 더미 데이터 ───────────────────────────────────────
DUMMY_EMAILS = [
    {
        "id": "001",
        "sender": "spam@promo-deals.com",
        "subject": "당신이 선택되었습니다! 지금 바로 클릭하세요!",
        "body": "축하합니다! 귀하는 100만원 경품 당첨자로 선정되었습니다. 개인정보를 입력하면 즉시 지급됩니다.",
        "date": "2026-05-30T09:00:00"
    },
    {
        "id": "002",
        "sender": "hr@company.com",
        "subject": "5월 급여 명세서 발송 안내",
        "body": "안녕하세요. 5월분 급여 명세서가 발송되었습니다. 이메일로 별도 회신은 불필요합니다.",
        "date": "2026-05-30T09:30:00"
    },
    {
        "id": "003",
        "sender": "ceo@partner-corp.com",
        "subject": "내일 오후 2시 미팅 가능하신가요?",
        "body": "안녕하세요. 다음 주 프로젝트 협업 관련해서 내일 오후 2시에 잠깐 미팅을 요청드립니다. 시간이 괜찮으실까요?",
        "date": "2026-05-30T10:00:00"
    },
    {
        "id": "004",
        "sender": "board@company.com",
        "subject": "[긴급] 2분기 예산 삭감 안건 결재 요청",
        "body": "이사회에서 2분기 마케팅 예산을 30% 삭감하는 안건이 올라왔습니다. 내일까지 결재 부탁드립니다.",
        "date": "2026-05-30T10:30:00"
    },
    {
        "id": "005",
        "sender": "newsletter@techblog.io",
        "subject": "[Tech Weekly] 이번 주 AI 뉴스 모음",
        "body": "이번 주 주요 AI 뉴스입니다: GPT-5 출시 예정, Claude 업데이트, Gemini 신기능 추가...",
        "date": "2026-05-30T11:00:00"
    },
    {
        "id": "006",
        "sender": "dev-team@company.com",
        "subject": "6월 3일 팀 회식 일정 안내",
        "body": "안녕하세요! 6월 3일 화요일 오후 6시에 강남역 근처 식당에서 팀 회식이 있습니다. 많은 참석 부탁드려요!",
        "date": "2026-05-30T11:30:00"
    },
    {
        "id": "007",
        "sender": "client@bigclient.com",
        "subject": "프로젝트 납기일 연장 요청",
        "body": "안녕하세요. 내부 사정으로 인해 6월 15일 납기일을 6월 30일로 연장 요청드립니다. 검토 후 회신 부탁드립니다.",
        "date": "2026-05-30T13:00:00"
    },
    {
        "id": "008",
        "sender": "system@github.com",
        "subject": "Your pull request has been merged",
        "body": "Pull request #42 'Fix login bug' has been successfully merged into main branch.",
        "date": "2026-05-30T14:00:00"
    }
]

def create_dummy_inbox():
    save_json(INBOX_PATH, DUMMY_EMAILS)
    # dummy_mails 폴더에도 개별 저장
    for email in DUMMY_EMAILS:
        path = os.path.join(DUMMY_DIR, f"{email['id']}.json")
        save_json(path, email)
    print(f"[Inbox] 더미 이메일 {len(DUMMY_EMAILS)}개 생성 완료")


# ── LLM 설정 ──────────────────────────────────────────
class EmailClassification(BaseModel):
    category: str = Field(description="spam | no_reply_needed | decision_needed | no_decision_needed | auto_reply")
    reason: str = Field(description="분류 이유 (한국어)")
    reply_subject: Optional[str] = Field(default=None)
    reply_body: Optional[str] = Field(default=None)
    schedule_title: Optional[str] = Field(default=None)
    schedule_time: Optional[str] = Field(default=None)

def get_chain():
    llm = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini", temperature=0)
    return llm.with_structured_output(EmailClassification)

PROMPT = PromptTemplate.from_template("""
당신은 이메일 분류 및 처리 에이전트입니다. 아래 이메일을 분석하고 카테고리를 분류하세요.

카테고리:
- spam: 광고, 피싱, 불필요한 홍보
- no_reply_needed: 단순 공지, 회신 불필요
- decision_needed: 사람의 판단이 필요한 메일
- no_decision_needed: 읽기만 하면 되는 정보성 메일
- auto_reply: 자동 답장 가능 (미팅/일정 제안, 간단한 문의)

규칙: 미팅/일정 제안은 auto_reply로 분류하고 수락 답장을 작성하세요.

Sender: {sender}
Subject: {subject}
Body: {body}
""")


# ── 액션 도구 ─────────────────────────────────────────
def action_spam(sender, reason):
    append_json(SPAM_PATH, {"sender": sender, "reason": reason, "registered_at": datetime.now().isoformat()})
    return f"스팸 등록 완료: {sender}"

def action_reply(sender, subject, body):
    append_json(REPLY_PATH, {"to": sender, "subject": subject, "body": body, "sent_at": datetime.now().isoformat()})
    return f"자동 답장 전송: {subject}"

def action_schedule(title, time_str):
    append_json(SCHEDULE_PATH, {"title": title, "time": time_str, "created_at": datetime.now().isoformat()})
    return f"일정 등록: {title} ({time_str})"


# ── 단일 이메일 처리 ──────────────────────────────────
def process_email(email: dict) -> dict:
    chain = get_chain()
    prompt_val = PROMPT.invoke({
        "sender": email.get("sender", ""),
        "subject": email.get("subject", ""),
        "body": email.get("body", "")
    })

    try:
        result: EmailClassification = chain.invoke(prompt_val)
    except Exception as e:
        return {"id": email.get("id"), "category": "error", "action": str(e)}

    cat = result.category
    action_log = ""

    if cat == "spam":
        action_log = action_spam(email.get("sender", ""), result.reason)
    elif cat == "auto_reply":
        action_log = action_reply(email.get("sender", ""), result.reply_subject, result.reply_body)
    elif cat == "decision_needed":
        action_log = "검토함 이동"
    else:
        action_log = "읽음 처리"

    if result.schedule_time:
        action_log += " | " + action_schedule(result.schedule_title, result.schedule_time)

    return {
        "id": email.get("id"),
        "subject": email.get("subject", ""),
        "category": cat,
        "reason": result.reason,
        "action": action_log
    }


# ── 오케스트레이터 ────────────────────────────────────
def run(emails: list):
    print(f"\n[Orchestrator] 총 {len(emails)}개 이메일 처리 시작")
    print(f"[Orchestrator] LLM: GPT-4o-mini | 병렬 워커: {MAX_WORKERS}개")
    print("=" * 65)

    start = time.time()
    results = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_email, e): e for e in emails}
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            results.append(res)
            print(f"[{res['id']}] category={res['category'].ljust(20)} | action={res['action']}")

    elapsed = time.time() - start
    print("=" * 65)
    print(f"[Orchestrator] 처리 완료 | 소요 시간: {elapsed:.2f}s\n")

    # 리포트 저장
    save_json(REPORT_PATH, {"processed_at": datetime.now().isoformat(), "results": results})

    # 요약
    from collections import Counter
    counts = Counter(r["category"] for r in results)
    print("[Summary]")
    print("-" * 30)
    for cat, count in counts.most_common():
        print(f"  {cat}: {count}건")
    print()
