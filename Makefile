.PHONY: install run web test clean

install:
	pip install -r requirements.txt

run:
	python src/chatbot.py

web:
	streamlit run web/app.py

test:
	python tests/test_chatbot.py

clean:
	rm -rf __pycache__
	rm -rf faiss_index/
	rm -rf logs/*.log

backup:
	python scripts/backup_data.py