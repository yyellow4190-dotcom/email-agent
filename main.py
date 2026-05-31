from agent import create_dummy_inbox, load_json, run, INBOX_PATH


def main():
    print("=" * 50)
    print("   AI Email Multi-Agent System")
    print("=" * 50)
    print("1. 더미 메일로 테스트")
    print("2. 기존 inbox.json 사용")
    print("-" * 50)

    choice = input("번호를 선택하세요 (1 또는 2): ").strip()

    if choice == "1":
        create_dummy_inbox()
    elif choice == "2":
        pass
    else:
        print("[Error] 잘못된 입력입니다.")
        return

    emails = load_json(INBOX_PATH, list)
    if not emails:
        print("[Error] 처리할 이메일이 없습니다.")
        return

    run(emails)


if __name__ == "__main__":
    main()
