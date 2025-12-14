make esplink
# query
./socgen/esp/esplink --load -i ./data_leon3/query_w_t.bin      -a 0x50000000  # 64 KB = 128 * 128 * 32bit
./socgen/esp/esplink --load -i ./data_leon3/query_b.bin        -a 0x50010000  # +0x10000 = 512 B

# key
./socgen/esp/esplink --load -i ./data_leon3/key_w_t.bin        -a 0x50010200  # +0x200
./socgen/esp/esplink --load -i ./data_leon3/key_b.bin          -a 0x50020200  # +0x10000

# value
./socgen/esp/esplink --load -i ./data_leon3/value_w_t.bin      -a 0x50020400  # +0x200
./socgen/esp/esplink --load -i ./data_leon3/value_b.bin        -a 0x50030400  # +0x10000

# dense
./socgen/esp/esplink --load -i ./data_leon3/dense_w_t.bin      -a 0x50030600  # +0x200
./socgen/esp/esplink --load -i ./data_leon3/dense_b.bin        -a 0x50040600  # +0x10000

# ffn1
./socgen/esp/esplink --load -i ./data_leon3/ffn1_w_t.bin       -a 0x50040800  # +0x200 128 * 512 * 32bit
./socgen/esp/esplink --load -i ./data_leon3/ffn1_b.bin         -a 0x50080800  # +0x40000

# ffn2
./socgen/esp/esplink --load -i ./data_leon3/ffn2_w_t.bin       -a 0x50081000
./socgen/esp/esplink --load -i ./data_leon3/ffn2_b.bin         -a 0x500C1000

# pooler
./socgen/esp/esplink --load -i ./data_leon3/pooler_w_t.bin     -a 0x500C1200
./socgen/esp/esplink --load -i ./data_leon3/pooler_b.bin       -a 0x500D1200

# classifier
./socgen/esp/esplink --load -i ./data_leon3/classifier_w_t.bin -a 0x500D1400
./socgen/esp/esplink --load -i ./data_leon3/classifier_b.bin   -a 0x500D1800

./socgen/esp/esplink --load -i ./data_leon3/love.bin           -a 0x500D1808   # 32*128*4 0x4000 bytes
./socgen/esp/esplink --load -i ./data_leon3/happy.bin          -a 0x500D5808
./socgen/esp/esplink --load -i ./data_leon3/great.bin          -a 0x500D9808
./socgen/esp/esplink --load -i ./data_leon3/thoughtful.bin     -a 0x500DD808
./socgen/esp/esplink --load -i ./data_leon3/confident.bin      -a 0x500E1808
./socgen/esp/esplink --load -i ./data_leon3/slow.bin           -a 0x500E5808
./socgen/esp/esplink --load -i ./data_leon3/boring.bin         -a 0x500E9808
./socgen/esp/esplink --load -i ./data_leon3/noisy.bin          -a 0x500ED808
./socgen/esp/esplink --load -i ./data_leon3/cringe.bin         -a 0x500F1808
./socgen/esp/esplink --load -i ./data_leon3/hollow.bin         -a 0x500F5808
