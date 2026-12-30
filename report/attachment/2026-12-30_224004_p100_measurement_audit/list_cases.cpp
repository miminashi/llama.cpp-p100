#include "main.cpp"
#include <typeinfo>
int list_main() {
    for (auto & tc : make_test_cases_eval()) printf("%s\t%s\n", typeid(*tc).name(), tc->vars().c_str());
    return 0;
}
