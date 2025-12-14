#!/bin/bash

# BERT 입력 문장들 (SEN_TYPE과 동일하게 맞춤)
declare -a SENTENCES=("love" "happy" "great" "thoughtful" "confident"
                      "slow" "boring" "noisy" "cringe" "hollow")

# 각 문장의 기대 라벨 (CPU 결과 기준으로 세팅)
declare -a LABELS=("Positive" "Positive" "Positive" "Positive" "Positive"
                   "Negative" "Negative" "Negative" "Negative" "Negative")

accuracy=0

rm -rf accuracy_sys.log accuracy_sys_res.log

ARCH=$1          # SMALL / MEDIUM / FAST 같은 거
LAYER=${LAYER:-0}  # 안 주면 기본 0 레이어

# 깨끗하게 빌드
make clean
ARCH=$ARCH make

for i in $(seq 0 9); do
    sent=${SENTENCES[$i]}
    label=${LABELS[$i]}

    echo "Processing sentence '${sent}' (expected: ${label})"

    # bert-run에 문장 이름을 goal로 넘김 → ./bert ... sent 로 실행됨
    ARCH=$ARCH LAYER=$LAYER make bert-run "${sent}" > accuracy_sys.log 2>&1

    # 로그에서 Positive / Negative 문자열이 기대 라벨과 일치하는지 체크
    if grep -q "${label}" accuracy_sys.log ; then
        echo "Correct classification"
        accuracy=$((accuracy+10))
    else
        echo "Wrong classification"
    fi
done

echo "The system accuracy is ${accuracy}%."
if [ ${accuracy} -ge 10 ] ; then
    echo "Accuracy test PASSED"
else
    echo "Accuracy test FAILED"
fi

echo "The system accuracy is ${accuracy}%." > accuracy_sys_res.log
if [ ${accuracy} -ge 10 ] ; then
    echo "System accuracy test PASSED" >> accuracy_sys_res.log
else
    echo "System accuracy test FAILED" >> accuracy_sys_res.log
fi
